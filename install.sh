#!/usr/bin/env bash
set -euo pipefail

# ===========================================================================
#  Q-OPSEC - Instalador do pacote para LINUX
# ---------------------------------------------------------------------------
#  Instala tudo que o Q-OPSEC precisa para rodar em Debian/Ubuntu:
#    - dependencias de sistema (build-essential cmake ninja git libssl python3
#      venv, JDK 17/21, Maven, Docker, clientes Mosquitto)
#    - ambiente virtual Python >= 3.12 (usa uv se o sistema for mais antigo)
#    - liboqs + liboqs-python compilados (PQC real, nao o pacote "oqs" do PyPI)
#    - ajusta services.yaml para 127.0.0.1 e gera segredos locais
#    - sobe infraestrutura Docker (PostgreSQL, MongoDB, Mosquitto)
#    - compila as APIs Java e inicia o orquestrador (porta 8090) + /start/all
#
#  Uso (one-liner, bash):
#    bash <(curl -fsSL https://raw.githubusercontent.com/DarlanNoetzold/Q-OPSEC/package/linux/install.sh)
#  ou
#    curl -fsSL https://raw.githubusercontent.com/DarlanNoetzold/Q-OPSEC/package/linux/install.sh -o /tmp/qopsec-install.sh \
#      && bash /tmp/qopsec-install.sh
#
#  Verificacao sem instalar nada:
#    bash /tmp/qopsec-install.sh --check
# ===========================================================================

# ------------------------------------------------------------- config
INSTALL_DIR="${INSTALL_DIR:-$HOME/Q-OPSEC}"
BRANCH="${BRANCH:-package/linux}"
REPO_URL="${REPO_URL:-https://github.com/DarlanNoetzold/Q-OPSEC.git}"
SKIP_DOCKER="${SKIP_DOCKER:-0}"
SKIP_JAVA_BUILD="${SKIP_JAVA_BUILD:-0}"
CHECK_ONLY=0
for a in "$@"; do
    case "$a" in
        --check|--dry-run) CHECK_ONLY=1 ;;
        -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    esac
done

# ------------------------------------------------------------- utils
step()   { echo; echo "=== $1 ==="; }
ok()     { echo "  [OK] $1"; }
warn()   { echo "  [AVISO] $1" >&2; }
fail()   { echo "  [ERRO] $1" >&2; exit 1; }
sudorun() {
    if [ "$(id -u)" -eq 0 ]; then "$@"; else sudo "$@"; fi
}
docker_run() {  # usa sudo quando o usuario ainda nao entrou no grupo docker
    if docker info >/dev/null 2>&1; then docker "$@"; else sudorun docker "$@"; fi
}
randpass() { head -c 24 /dev/urandom | base64 | tr -dc 'A-Za-z0-9' | head -c 24; }
wait_health() {  # wait_health URL NOME [TENTATIVAS]
    local url="$1" nome="$2" attempts="${3:-36}" i=1
    while [ "$i" -le "$attempts" ]; do
        if curl -sf -o /dev/null --max-time 5 "$url"; then ok "$nome pronto (tentativa $i)"; return 0; fi
        echo "  aguardando $nome ($i/$attempts)..."; sleep 5; i=$((i+1))
    done
    warn "$nome nao respondeu apos $((attempts*5))s"; return 1
}
apt_has() { apt-cache show "$1" >/dev/null 2>&1; }
apt_install() {  # instala so o que existe no apt; nunca aborta o instalador
    local pkgs=() p
    for p in "$@"; do
        if apt_has "$p"; then pkgs+=("$p"); else warn "pacote '$p' indisponivel neste apt (ignorado)"; fi
    done
    [ "${#pkgs[@]}" -eq 0 ] && return 0
    sudorun env DEBIAN_FRONTEND=noninteractive apt-get install -y "${pkgs[@]}" \
        || warn "apt-get falhou em: ${pkgs[*]}"
}
py312() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' >/dev/null 2>&1; }

# ------------------------------------------------------------- root?
if [ "$(id -u)" -ne 0 ]; then
    if [ "$(command -v sudo)" ]; then
        echo "Sem root; o instalador vai usar sudo quando precisar."
    else
        fail "Rode como root ou instale sudo."
    fi
fi

BASE_MISSING=0
command -v curl >/dev/null 2>&1 || BASE_MISSING=1
command -v git  >/dev/null 2>&1 || BASE_MISSING=1

step "[1/11] Verificacao do sistema"
if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    echo "  Distro: ${PRETTY_NAME:-desconhecida}"
fi
echo "  Arquitetura: $(uname -m)"
AVAIL_GB=$(df -Pk "$HOME" | awk 'NR==2 {printf "%d", $4/1024/1024}')
echo "  Disco livre em $HOME: ${AVAIL_GB} GB"
[ "${AVAIL_GB:-0}" -ge 8 ] || warn "menos de 8 GB livres; a instalacao pode falhar por falta de espaco"

# Python >= 3.12 (numpy 2.5 / scipy 1.18 exigem)
PYBIN=""
for c in python3.13 python3.12 python3; do
    if command -v "$c" >/dev/null 2>&1 && py312 "$c"; then PYBIN="$(command -v "$c")"; break; fi
done
if [ -n "$PYBIN" ]; then
    ok "Python $("$PYBIN" -V 2>&1 | awk '{print $2}') em $PYBIN"
else
    warn "nenhum Python >= 3.12 encontrado; sera instalado via uv"
fi

if [ "$CHECK_ONLY" = "1" ]; then
    step "Modo --check: nada foi instalado"
    echo "  curl:   $(command -v curl >/dev/null 2>&1 && echo presente || echo 'ausente (sera instalado)')"
    echo "  git:    $(command -v git >/dev/null 2>&1 && echo presente || echo 'ausente (sera instalado)')"
    echo "  Docker: $(command -v docker >/dev/null 2>&1 && docker --version || echo 'ausente (sera instalado)')"
    echo "  Java:   $(command -v javac >/dev/null 2>&1 && javac -version 2>&1 || echo 'ausente (sera instalado)')"
    echo "  Maven:  $(command -v mvn >/dev/null 2>&1 && mvn -v 2>/dev/null | head -1 || echo 'ausente (sera instalado)')"
    echo "  Para instalar: bash $0"
    exit 0
fi

if [ "$BASE_MISSING" = "1" ]; then
    command -v apt-get >/dev/null 2>&1 || fail "curl/git ausentes e apt-get indisponivel; instale curl e git manualmente"
    sudorun apt-get update -qq || warn "apt-get update falhou; usando indices existentes"
    apt_install curl git ca-certificates
fi
command -v curl >/dev/null 2>&1 || fail "curl obrigatorio (apt-get install -y curl)"
command -v git  >/dev/null 2>&1 || fail "git obrigatorio (apt-get install -y git)"

step "[2/11] Dependencias de sistema (apt)"
sudorun apt-get update -qq || warn "apt-get update falhou; usando indices existentes"
apt_install curl git ca-certificates \
    build-essential cmake ninja-build pkg-config libssl-dev \
    python3-dev python3-venv python3-pip \
    maven \
    docker.io \
    mosquitto-clients

# JDK 21 quando existir; 17 atende os poms (java.version=17).
# Checa javac, nao java: o Maven arrasta default-jre-headless e "java" existe sem JDK.
if ! command -v javac >/dev/null 2>&1; then
    apt_install openjdk-21-jdk
    command -v javac >/dev/null 2>&1 || apt_install openjdk-17-jdk
fi
if command -v javac >/dev/null 2>&1; then
    ok "JDK: $(javac -version 2>&1)"
else
    warn "javac ausente; as APIs Spring nao vao compilar nem subir"
fi

# docker compose v2 e opcional (o instalador usa apenas 'docker run')
if ! docker compose version >/dev/null 2>&1; then
    apt_install docker-compose-v2 docker-compose-plugin || true
fi
command -v docker >/dev/null 2>&1 || fail "Docker nao instalado. Instale docker.io/docker-ce e rode de novo."
ok "dependencias de sistema instaladas"

if [ "$(id -u)" -ne 0 ]; then
    sudorun usermod -aG docker "$USER" 2>/dev/null || true
fi

step "[3/11] Carregando codigo do Q-OPSEC ($BRANCH)"
if [ -f "$INSTALL_DIR/services.yaml" ]; then
    echo "  repositorio ja existe em $INSTALL_DIR (reutilizando)"
    cd "$INSTALL_DIR"
    git fetch origin "$BRANCH" >/dev/null 2>&1 || true
    git checkout "$BRANCH" 2>/dev/null || true
else
    mkdir -p "$(dirname "$INSTALL_DIR")"
    git clone --branch "$BRANCH" --depth 1 "$REPO_URL" "$INSTALL_DIR" \
        || fail "clone falhou; confira acesso a $REPO_URL"
    cd "$INSTALL_DIR"
    ok "clonado em $INSTALL_DIR"
fi

step "[4/11] Ajustando services.yaml e configs para host local"
SVY="$INSTALL_DIR/services.yaml"
[ -f "$SVY" ] || fail "services.yaml nao encontrado em $INSTALL_DIR"
if [ ! -f "$SVY.orig" ]; then
    cp "$SVY" "$SVY.orig"
fi
sed -i 's/192\.168\.18\.18/127.0.0.1/g' "$SVY"
# configs Python de runtime tambem trazem o IP fixo (handshake_negotiator, KDE, common)
mapfile -t CFG_FILES < <(grep -rl '192\.168\.18\.18' "$INSTALL_DIR" \
    --include='*.py' --include='*.properties' 2>/dev/null \
    | grep -vE '/(qopsec_env|tests|\.git)/' | grep -vE '/test_[^/]*\.py$' || true)
for f in "${CFG_FILES[@]}"; do
    sed -i 's/192\.168\.18\.18/127.0.0.1/g' "$f"
done
# monitoring: datasource do Grafana, scrape configs do Prometheus e dashboards
if [ -d "$INSTALL_DIR/monitoring" ]; then
    find "$INSTALL_DIR/monitoring" -type f \( -name '*.yml' -o -name '*.yaml' -o -name '*.json' \) \
        -exec sed -i 's/192\.168\.18\.18/127.0.0.1/g' {} +
fi
ok "base_url 192.168.18.18 -> 127.0.0.1 (services.yaml + ${#CFG_FILES[@]} config(s) Python + monitoring)"

step "[5/11] Segredos locais (Redis/RabbitMQ)"
SECRETS_DIR="$HOME/.config/qopsec"
SECRETS_FILE="$SECRETS_DIR/middleware.env"
mkdir -p "$SECRETS_DIR"
if [ -f "$SECRETS_FILE" ]; then
    ok "$SECRETS_FILE ja existe (mantido)"
else
    REDIS_PASS="$(randpass)"
    RABBIT_USER="qopsec"
    RABBIT_PASS="$(randpass)"
    cat > "$SECRETS_FILE" <<EOF
QOPSEC_REDIS_PASSWORD=$REDIS_PASS
QOPSEC_RABBITMQ_USER=$RABBIT_USER
QOPSEC_RABBITMQ_PASSWORD=$RABBIT_PASS
QOPSEC_REDIS_URL=redis://:$REDIS_PASS@127.0.0.1:6380/0
QOPSEC_RABBITMQ_URL=amqp://$RABBIT_USER:$RABBIT_PASS@127.0.0.1:5673/%2F
EOF
    chmod 600 "$SECRETS_FILE"
    ok "segredos gerados em $SECRETS_FILE (NUNCA versionar)"
fi

step "[6/11] Ambiente virtual Python (>= 3.12)"
VENV="$INSTALL_DIR/qopsec_env"
if [ -n "$PYBIN" ]; then
    if [ ! -x "$VENV/bin/python" ] || ! py312 "$VENV/bin/python"; then
        rm -rf "$VENV"
        "$PYBIN" -m venv "$VENV" || fail "falha ao criar venv com $PYBIN"
    fi
else
    if ! command -v uv >/dev/null 2>&1; then
        echo "  instalando uv (gerenciador de Python standalone)..."
        curl -fsSL https://astral.sh/uv/install.sh | sh || fail "falha ao instalar uv"
        export PATH="$HOME/.local/bin:$PATH"
    fi
    command -v uv >/dev/null 2>&1 || fail "uv nao encontrado apos instalacao"
    uv python install 3.12 || fail "uv nao conseguiu baixar o Python 3.12"
    PYBIN="$(uv python find 3.12)" || fail "uv python find 3.12 falhou"
    rm -rf "$VENV"
    "$PYBIN" -m venv "$VENV" || fail "falha ao criar venv com $PYBIN"
fi
VPY="$VENV/bin/python"
py312 "$VPY" || fail "venv criado com Python < 3.12 ($("$VPY" -V 2>&1)); remova $VENV e rode de novo"
ok "venv em $VENV ($("$VPY" -V 2>&1))"
"$VPY" -m pip install --upgrade pip setuptools wheel -q

step "[7/11] Dependencias Python (pode demorar MUITO)"
echo "  numpy/pandas/scipy/matplotlib/scikit-learn..."
"$VPY" -m pip install -q numpy==2.5.1 pandas==3.0.5 scipy==1.18.0 matplotlib seaborn scikit-learn==1.9.0 \
    || fail "falha nas dependencias base (numpy/pandas/scipy/scikit-learn)"

echo "  xgboost/catboost/lightgbm..."
"$VPY" -m pip install -q xgboost catboost lightgbm || warn "falha em xgboost/catboost/lightgbm"

echo "  torch (CPU)..."
"$VPY" -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu || warn "falha no torch (CUDA opcional)"

echo "  qiskit/qiskit-aer..."
"$VPY" -m pip install -q qiskit==2.5.1 qiskit-aer==0.17.2 || warn "falha no qiskit"

echo "  requirements raiz e submodulos..."
mapfile -t REQ_FILES < <(find "$INSTALL_DIR" -name 'requirements*.txt' \
    -not -path '*qopsec_env*' -not -path '*/.liboqs/*' -not -path '*/liboqs/*' 2>/dev/null | sort)
# raiz primeiro: os pins dos submodulos (mais especificos) precisam vencer no final
mapfile -t REQ_FILES < <(printf '%s\n' "${REQ_FILES[@]}" | awk '{ if ($0 ~ /\/requirements\.txt$/) print NR"\t"$0; else print NR+10000"\t"$0 }' | sort -n | cut -f2)
for req in "${REQ_FILES[@]}"; do
    echo "    -> ${req#$INSTALL_DIR/}"
    "$VPY" -m pip install -q -r "$req" || warn "pip falhou em ${req#$INSTALL_DIR/}"
done

# beanie 2.x chama client.append_metadata, que o motor 3.7 removeu; o trio abaixo
# e o conjunto testado que importa e inicializa contra o Mongo com autenticacao
"$VPY" -m pip install -q 'beanie==1.29.0' 'motor==3.6.1' 'pymongo==4.9.2' \
    || warn "falha ao fixar beanie/motor/pymongo"
ok "dependencias Python instaladas"

step "[8/11] Criptografia pos-quantica (liboqs + liboqs-python)"
if "$VPY" -c 'import oqs, sys; sys.exit(0 if hasattr(oqs, "KeyEncapsulation") else 1)' >/dev/null 2>&1; then
    ok "liboqs-python ja disponivel"
else
    # o pacote "oqs" do PyPI NAO e o liboqs-python; remove para nao sombrear o import
    "$VPY" -m pip uninstall -y oqs >/dev/null 2>&1 || true
    LIBOQS_SRC="${LIBOQS_SRC:-$HOME/.cache/qopsec/liboqs}"
    if [ ! -d "$LIBOQS_SRC/.git" ]; then
        mkdir -p "$(dirname "$LIBOQS_SRC")"
        git clone --depth 1 --branch main https://github.com/open-quantum-safe/liboqs.git "$LIBOQS_SRC" \
            || warn "clone do liboqs falhou"
    fi
    if [ -d "$LIBOQS_SRC" ]; then
        cmake -S "$LIBOQS_SRC" -B "$LIBOQS_SRC/build" -GNinja \
            -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
            -DOQS_BUILD_ONLY_LIB=ON -DOQS_USE_OPENSSL=ON >/dev/null \
            || warn "cmake do liboqs falhou"
        cmake --build "$LIBOQS_SRC/build" --parallel "$(nproc)" >/dev/null \
            || warn "build do liboqs falhou"
        sudorun cmake --install "$LIBOQS_SRC/build" >/dev/null || warn "install do liboqs falhou"
        sudorun ldconfig 2>/dev/null || true
    fi
    "$VPY" -m pip install -q liboqs-python || warn "pip install liboqs-python falhou"
    if "$VPY" -c 'import oqs; print("  [OK] liboqs-python:", len(oqs.get_enabled_kem_mechanisms()), "KEMs,", len(oqs.get_enabled_sig_mechanisms()), "assinaturas")'; then
        :
    else
        warn "PQC indisponivel: o KMS sobe, mas sem ML-KEM/ML-DSA via liboqs"
    fi
fi

step "[9/11] Infraestrutura Docker (postgres/mongo/mosquitto)"
if [ "$SKIP_DOCKER" = "1" ] || [ "$SKIP_DOCKER" = "true" ]; then
    warn "SKIP_DOCKER ativo; pula containers de infra (orquestrador pode nao subir sozinho)"
else
    echo "  aguardando daemon Docker..."
    docker_ok=0
    for i in $(seq 1 30); do
        if docker_run info >/dev/null 2>&1; then docker_ok=1; break; fi
        echo "    aguardando daemon ($i/30)..."; sleep 5
    done
    [ "$docker_ok" = "1" ] || fail "daemon Docker nao responde. Inicie o servico (systemctl start docker) e rode de novo."

    # --- postgres ---
    if docker_run ps -a --format '{{.Names}}' | grep -qx qopsec-postgres; then
        echo "  container qopsec-postgres ja existe"
        docker_run start qopsec-postgres >/dev/null 2>&1 || true
    else
        echo "  subindo qopsec-postgres (postgres:16)..."
        docker_run run -d --name qopsec-postgres --restart unless-stopped \
            -p 5432:5432 -e POSTGRES_PASSWORD=postgres postgres:16 >/dev/null \
            || warn "falha ao subir qopsec-postgres"
    fi
    echo "  aguardando postgres..."
    for i in $(seq 1 30); do
        if docker_run exec qopsec-postgres pg_isready -U postgres >/dev/null 2>&1; then break; fi
        sleep 3
    done
    echo "  criando bancos dos servicos Java..."
    for db in context_db intercept_db validation_send; do
        if ! docker_run exec qopsec-postgres psql -U postgres -tAc "SELECT 1 FROM pg_database WHERE datname='$db'" 2>/dev/null | grep -q 1; then
            docker_run exec qopsec-postgres psql -U postgres -c "CREATE DATABASE $db" >/dev/null 2>&1 \
                && echo "    banco $db criado" || warn "falha ao criar banco $db"
        fi
    done

    # --- mongo ---
    if docker_run ps -a --format '{{.Names}}' | grep -qx qopsec-mongo; then
        echo "  container qopsec-mongo ja existe"
        docker_run start qopsec-mongo >/dev/null 2>&1 || true
    else
        echo "  subindo qopsec-mongo (mongo:7)..."
        docker_run run -d --name qopsec-mongo --restart unless-stopped \
            -p 27017:27017 \
            -e MONGO_INITDB_ROOT_USERNAME=daily \
            -e MONGO_INITDB_ROOT_PASSWORD=daily123 \
            mongo:7 >/dev/null || warn "falha ao subir qopsec-mongo"
    fi

    # --- mosquitto (nao instalamos o broker do apt para nao disputar a 1883) ---
    if docker_run ps -a --format '{{.Names}}' | grep -qx qopsec-mosquitto; then
        echo "  container qopsec-mosquitto ja existe"
        docker_run start qopsec-mosquitto >/dev/null 2>&1 || true
    elif ss -ltn 2>/dev/null | grep -q ':1883 '; then
        warn "porta 1883 ja ocupada (broker local?); pulando qopsec-mosquitto"
    else
        echo "  subindo qopsec-mosquitto (eclipse-mosquitto:2)..."
        docker_run run -d --name qopsec-mosquitto --restart unless-stopped \
            -p 1883:1883 eclipse-mosquitto:2 >/dev/null || warn "falha ao subir qopsec-mosquitto"
    fi
    # pre-pull das imagens gerenciadas pelo orquestrador: sem isso o /start/all
    # fica minutos puxando imagem e o instalador parece travado
    for img in redis:7.4.3 rabbitmq:3.13-management prom/prometheus grafana/grafana \
               otel/opentelemetry-collector-contrib:0.115.1; do
        if docker_run image inspect "$img" >/dev/null 2>&1; then
            echo "  imagem $img ja presente"
        else
            echo "  baixando $img..."
            docker_run pull -q "$img" >/dev/null 2>&1 || warn "falha ao baixar $img"
        fi
    done
    ok "infra docker pronta"
fi

# prometheus roda como uid 65534 e precisa escrever no TSDB montado do host
mkdir -p "$INSTALL_DIR/logs/prometheus"
sudorun chown -R 65534:65534 "$INSTALL_DIR/logs/prometheus" 2>/dev/null || true

step "[10/11] Compilando APIs Java (mvn package)"
if [ "$SKIP_JAVA_BUILD" = "1" ] || [ "$SKIP_JAVA_BUILD" = "true" ]; then
    warn "SKIP_JAVA_BUILD ativo; o primeiro start usara mvn spring-boot:run"
elif ! command -v mvn >/dev/null 2>&1; then
    warn "mvn ausente; as APIs Spring nao vao subir"
elif ! command -v javac >/dev/null 2>&1; then
    warn "javac ausente (so JRE instalado); pule com SKIP_JAVA_BUILD=1 ou instale openjdk-21-jdk"
else
    for d in context_api interceptor_api validation_send_api; do
        if [ -f "$INSTALL_DIR/$d/pom.xml" ]; then
            echo "  compilando $d..."
            if ( cd "$INSTALL_DIR/$d" && mvn -q -B -DskipTests package ); then
                ok "$d compilado"
            else
                warn "$d falhou no build; o start tentara mvn spring-boot:run"
            fi
        fi
    done
fi

step "[11/11] Iniciando orquestrador (porta 8090)"
mkdir -p "$INSTALL_DIR/logs"
STUP="$INSTALL_DIR/start_qopsec_linux.sh"
if [ -f "$STUP" ]; then (cd "$INSTALL_DIR" && bash "$STUP" --skip-services); fi

if wait_health "http://127.0.0.1:8090/architecture/status" "Orquestrador" 36; then
    echo "  disparando /start/all em background..."
    ( curl -sf --max-time 1200 -X POST "http://127.0.0.1:8090/start/all" >/dev/null 2>&1 \
        && echo "  [OK] /start/all concluido" >> "$INSTALL_DIR/logs/start_all.log" \
        || echo "  [AVISO] /start/all nao concluiu" >> "$INSTALL_DIR/logs/start_all.log" ) &
    ok "/start/all disparado (acompanhe em logs/start_all.log)"
else
    fail "Orquestrador nao subiu; veja $INSTALL_DIR/logs/qopsec.err.log"
fi

step "Validando servicos (com retentativa)"
healths=(
    "http://127.0.0.1:65534/actuator/health|context_api (Spring, 65534)"
    "http://127.0.0.1:8080/actuator/health|interceptor_api (Spring, 8080)"
    "http://127.0.0.1:8005/actuator/health|validation_send_api (Spring, 8005)"
    "http://127.0.0.1:8001/health|handshake_negotiator (8001)"
    "http://127.0.0.1:8003/health|key_destination_engine (8003)"
    "http://127.0.0.1:8004/health|crypto_module (8004)"
    "http://127.0.0.1:8000/health|risk_service (8000)"
    "http://127.0.0.1:8083/health|confiability_service (8083)"
    "http://127.0.0.1:8088/api/v1/health|classification_agent (8088)"
    "http://127.0.0.1:9009/health|rl_engine (9009)"
    "http://127.0.0.1:3001/api/health|grafana (3001)"
    "http://127.0.0.1:9091/-/healthy|prometheus (9091)"
)
pending=("${healths[@]}")
for round in $(seq 1 120); do
    still=()
    for entry in "${pending[@]}"; do
        url="${entry%%|*}"; nome="${entry##*|}"
        if curl -sf -o /dev/null --max-time 10 "$url" 2>/dev/null; then ok "$nome"; else still+=("$entry"); fi
    done
    pending=("${still[@]}")
    [ "${#pending[@]}" -eq 0 ] && break
    [ "$round" -lt 120 ] && sleep 5
done
if [ "${#pending[@]}" -gt 0 ]; then
    for entry in "${pending[@]}"; do warn "${entry##*|} fora do ar"; done
    warn "veja $INSTALL_DIR/logs/<servico>.log"
fi

step "Pipeline de ponta a ponta"
if curl -sf -X POST "http://127.0.0.1:8090/run-pipeline" \
        -H 'Content-Type: application/json' \
        -d '{"source":"10.0.0.1","destination":"http://127.0.0.1:9999","data":{"payload":"smoke-test"}}' \
        -o /tmp/qopsec-pipeline.json; then
    if "$VPY" - <<'PY'
import json, sys
try:
    d = json.load(open("/tmp/qopsec-pipeline.json"))
except Exception:
    sys.exit(1)
steps = d.get("steps") or []
failed = [s for s in steps if s.get("status") == "failed"]
sys.exit(0 if d.get("pipeline_status") == "completed" and not failed else 1)
PY
    then ok "pipeline completed sem steps failed"
    else warn "pipeline respondeu, mas nao terminou em completed (veja /tmp/qopsec-pipeline.json)"
    fi
else
    warn "POST /run-pipeline falhou (servicos ainda subindo?)"
fi

step "INSTALACAO CONCLUIDA"
echo
echo "  Orquestrador:  http://127.0.0.1:8090"
echo "  Grafana:       http://127.0.0.1:3001"
echo "  RabbitMQ mgmt: http://127.0.0.1:15673 (user: qopsec)"
echo "  Segredos:      $SECRETS_FILE"
echo "  Iniciar de novo:  bash $INSTALL_DIR/start_qopsec_linux.sh"
echo "  Parar:            bash $INSTALL_DIR/stop_qopsec_linux.sh"
echo
echo "  Se o Docker foi configurado agora, pode ser preciso 'newgrp docker' "
echo "  ou reabrir o terminal para o usuario usar docker sem sudo."
