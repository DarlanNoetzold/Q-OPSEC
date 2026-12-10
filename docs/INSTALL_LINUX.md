# Tutorial de instalação — Q-OPSEC no Linux (`package/linux`)

Guia passo a passo para instalar, verificar, operar e atualizar o Q-OPSEC em
Debian/Ubuntu usando a branch de distribuição `package/linux`.

Tempo estimado: **25–45 min** (a maior parte é download e compilação de
dependências Python e do liboqs). Espaço em disco: **~10 GB** livres.

---

## 1. Requisitos

| Item | Mínimo |
| --- | --- |
| Distribuição | Debian 12/13, Ubuntu 22.04/24.04 ou derivada com `apt` |
| Arquitetura | x86_64 ou arm64 |
| Memória | 8 GB (16 GB recomendado para treinar modelos) |
| Disco | 10 GB livres |
| Python | 3.12+ (o instalador baixa um Python 3.12 via `uv` se o sistema tiver versão menor) |
| Acesso | usuário com `sudo` (ou root) |
| Rede | saída para `github.com`, `pypi.org`, `astral.sh` e Docker Hub |
| Programas | `curl` e `git` (o instalador instala o resto, inclusive eles) |

Portas que precisam estar livres: **8090, 8000–8005, 8080, 8083, 8088, 9009,
65534, 5432, 6380, 5673, 15673, 9091, 3001, 1883, 27017**.

> **Por que Python 3.12+?** `numpy==2.5.1` e `scipy==1.18.0` (pinados no
> `requirements.txt`) não publicam wheels para 3.10/3.11. Em Debian 12 (3.11) e
> Ubuntu 22.04 (3.10) o instalador detecta isso e cria o venv com um Python 3.12
> baixado pelo `uv`, sem mexer no Python do sistema.

---

## 2. Instalação em um comando

### 2.1 Forma direta (pipe)

```bash
bash <(curl -fsSL https://raw.githubusercontent.com/DarlanNoetzold/Q-OPSEC/package/linux/install.sh)
```

### 2.2 Forma em duas etapas (recomendada: permite ler o script antes)

```bash
curl -fsSL https://raw.githubusercontent.com/DarlanNoetzold/Q-OPSEC/package/linux/install.sh -o /tmp/qopsec-install.sh
less /tmp/qopsec-install.sh          # inspeção opcional
bash /tmp/qopsec-install.sh
```

### 2.3 Conferir o ambiente sem instalar nada

```bash
bash /tmp/qopsec-install.sh --check
```

Mostra distro, disco livre, Python encontrado e o que falta (curl, git, Docker,
Java, Maven), sem alterar o sistema.

O instalador usa `sudo` quando necessário. Se você já é root, ele não pede senha.

---

## 3. O que o instalador faz

O script executa onze etapas e imprime `[OK]`/`[AVISO]` em cada uma. Falhas em
itens opcionais (xgboost, torch, qiskit, liboqs) viram aviso e não abortam a
instalação.

| Etapa | Ação |
| --- | --- |
| 1/11 | Verifica distro, arquitetura, disco livre e procura Python ≥ 3.12 |
| 2/11 | `apt-get install` tolerante: instala só o que existe no apt (`build-essential`, `cmake`, `ninja-build`, `libssl-dev`, `python3-dev/venv/pip`, `maven`, `docker.io`, `mosquitto-clients`); JDK 21 com fallback para 17; adiciona o usuário ao grupo `docker` |
| 3/11 | Clona a branch `package/linux` em `~/Q-OPSEC` (reutiliza o diretório se já existir) |
| 4/11 | Copia `services.yaml` para `services.yaml.orig` e troca `192.168.18.18` por `127.0.0.1` (idempotente) |
| 5/11 | Gera `~/.config/qopsec/middleware.env` (0600) com senhas aleatórias de Redis e RabbitMQ |
| 6/11 | Cria o venv `qopsec_env` com Python ≥ 3.12 (via `uv` quando o sistema é mais antigo) |
| 7/11 | Instala numpy/pandas/scipy/scikit-learn, xgboost/catboost/lightgbm, torch (CPU), qiskit/qiskit-aer e todos os `requirements*.txt` do repositório |
| 8/11 | Compila o **liboqs** e instala o **liboqs-python** (PQC real: ML-KEM/ML-DSA), com teste de fumaça que lista os mecanismos habilitados |
| 9/11 | Sobe `qopsec-postgres` (16), `qopsec-mongo` (7) e `qopsec-mosquitto` (2) e cria os bancos `context_db`, `intercept_db` e `validation_send` |
| 10/11 | Compila as três APIs Spring (`mvn package`) para o primeiro start não baixar o mundo Maven |
| 11/11 | Inicia o orquestrador na 8090, dispara `POST /start/all`, valida os dez serviços Python e as três APIs Java com retentativa e roda um pipeline de ponta a ponta |

Redis, RabbitMQ, Prometheus, Grafana e o coletor OTLP **não** são criados pelo
instalador: eles sobem como containers gerenciados pelo próprio orquestrador
(label `com.qopsec.managed-by=orchestrator`), com portas presas a `127.0.0.1`.

O instalador **não** instala o broker `mosquitto` do apt (apenas os clientes),
para não disputar a porta 1883 com o container `qopsec-mosquitto`. Se a 1883 já
estiver ocupada por outro broker, o container é pulado com aviso.

---

## 4. Instalação com parâmetros

Todas as variáveis são opcionais e vão antes do `bash`:

```bash
INSTALL_DIR=/opt/qopsec \
BRANCH=package/linux \
REPO_URL=https://github.com/DarlanNoetzold/Q-OPSEC.git \
SKIP_DOCKER=0 \
SKIP_JAVA_BUILD=0 \
bash /tmp/qopsec-install.sh
```

| Variável | Padrão | Para quê |
| --- | --- | --- |
| `INSTALL_DIR` | `$HOME/Q-OPSEC` | diretório de instalação |
| `BRANCH` | `package/linux` | branch clonada |
| `REPO_URL` | `https://github.com/DarlanNoetzold/Q-OPSEC.git` | fork espelho |
| `SKIP_DOCKER` | `0` | `1` pula os containers de infra (Postgres/Mongo/Mosquitto) |
| `SKIP_JAVA_BUILD` | `0` | `1` pula o `mvn package` das APIs Spring |
| `LIBOQS_SRC` | `~/.cache/qopsec/liboqs` | onde o fonte do liboqs é clonado/compilado |

---

## 5. Verificação pós-instalação

```bash
curl -s http://127.0.0.1:8090/architecture/status | python3 -m json.tool
```

Esperado: quatro blocos (`pipeline`, `resilience`, `rate_limit`, `tracing`), com
`rate_limit.backend` = `redis` e `tracing.enabled` = `true`.

Serviços e portas:

| Serviço | URL |
| --- | --- |
| Orquestrador | http://127.0.0.1:8090 |
| Grafana | http://127.0.0.1:3001 |
| Prometheus | http://127.0.0.1:9091 |
| RabbitMQ mgmt | http://127.0.0.1:15673 (usuário `qopsec`, senha em `middleware.env`) |
| risk_service | http://127.0.0.1:8000/health |
| handshake_negotiator | http://127.0.0.1:8001/health |
| kms_service | http://127.0.0.1:8002/health |
| key_destination_engine | http://127.0.0.1:8003/health |
| crypto_module | http://127.0.0.1:8004/health |
| validation_send_api | http://127.0.0.1:8005/actuator/health |
| interceptor_api | http://127.0.0.1:8080/actuator/health |
| confiability_service | http://127.0.0.1:8083/health |
| classification_agent | http://127.0.0.1:8088/api/v1/health |
| rl_engine | http://127.0.0.1:9009/health |
| context_api | http://127.0.0.1:65534/actuator/health |

Pipeline completo de ponta a ponta:

```bash
curl -s -X POST http://127.0.0.1:8090/run-pipeline \
  -H 'Content-Type: application/json' \
  -d '{"source":"10.0.0.1","destination":"10.0.0.2"}' | python3 -m json.tool
```

Esperado: `"status": "succeeded"`, `"steps"` com 11 entradas e `"failed_steps": []`.

Conferir o PQC (liboqs):

```bash
~/Q-OPSEC/qopsec_env/bin/python -c \
  'import oqs; print(len(oqs.get_enabled_kem_mechanisms()), "KEMs", len(oqs.get_enabled_sig_mechanisms()), "sigs")'
```

Esperado: dezenas de KEMs e assinaturas (ML-KEM, ML-DSA, Falcon, SPHINCS+...).
Se falhar, veja a seção 8.

---

## 6. Operação do dia a dia

```bash
bash ~/Q-OPSEC/start_qopsec_linux.sh                      # sobe orquestrador + serviços
bash ~/Q-OPSEC/start_qopsec_linux.sh --skip-services      # só o orquestrador
bash ~/Q-OPSEC/stop_qopsec_linux.sh                       # para serviços e orquestrador
bash ~/Q-OPSEC/stop_qopsec_linux.sh --remove-containers   # remove também postgres/mongo/mosquitto
```

Logs:

| Arquivo | Conteúdo |
| --- | --- |
| `~/Q-OPSEC/logs/qopsec.out.log` | stdout do orquestrador |
| `~/Q-OPSEC/logs/qopsec.err.log` | stderr do orquestrador |
| `~/Q-OPSEC/logs/<serviço>.log` | log de cada serviço de processo |
| `~/Q-OPSEC/logs/orchestrator.pid` | PID do orquestrador |

Subir ou parar um serviço isolado:

```bash
curl -X POST http://127.0.0.1:8090/services/kms_service/start
curl -X POST http://127.0.0.1:8090/services/kms_service/stop
curl -s  http://127.0.0.1:8090/services | python3 -m json.tool
```

---

## 7. Atualização

O instalador reutiliza o repositório existente, mas **não** faz `pull`. Para
atualizar para o último commit da branch:

```bash
cd ~/Q-OPSEC
git fetch origin package/linux
git checkout package/linux
git reset --hard origin/package/linux
bash install.sh
```

O `reset --hard` descarta a troca de IP feita em `services.yaml`; o `install.sh`
reaplica a substituição para `127.0.0.1` em toda execução. O backup original
continua em `services.yaml.orig`.

---

## 8. Problemas comuns

| Sintoma | Causa | Correção |
| --- | --- | --- |
| `permission denied` ao usar `docker` | usuário ainda não está no grupo `docker` | `newgrp docker` ou reabra a sessão (o instalador usa `sudo docker` até lá) |
| `daemon Docker nao responde` | serviço parado | `sudo systemctl start docker` e rode o instalador de novo |
| `Orquestrador nao subiu` | porta 8090 ocupada ou erro no venv | `ss -ltnp \| grep 8090` e `tail -50 ~/Q-OPSEC/logs/qopsec.err.log` |
| `venv criado com Python < 3.12` | venv antigo no diretório | `rm -rf ~/Q-OPSEC/qopsec_env` e rode o instalador de novo |
| `uv nao conseguiu baixar o Python 3.12` | sem saída para `astral.sh`/GitHub | instale Python 3.12 pelo apt (`python3.12-venv`) ou use Ubuntu 24.04 |
| `PQC indisponivel` / `liboqs-python` falhou | falta compilador/libssl ou build do liboqs quebrou | `sudo apt-get install -y build-essential cmake ninja-build libssl-dev pkg-config` e rode `bash install.sh` de novo (etapa 8) |
| APIs Java fora do ar | Postgres não subiu, banco ausente ou build falhou | `docker logs qopsec-postgres`, confira `context_db`, `intercept_db`, `validation_send` e `~/Q-OPSEC/logs/<api>.log` |
| `pip` falha em `torch` | índice CPU inacessível | `~/Q-OPSEC/qopsec_env/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| `porta 1883 ja ocupada` | broker local (ex.: mosquitto do apt) | `sudo systemctl stop mosquitto` ou remova o pacote; o container `qopsec-mosquitto` é opcional |
| Serviço reinicia em loop | dependência ainda subindo | aguarde 60 s e confira `curl :8090/services` |

---

## 9. Desinstalação

```bash
bash ~/Q-OPSEC/stop_qopsec_linux.sh --remove-containers
docker rm -f qopsec-redis qopsec-rabbitmq qopsec-prom qopsec-graf 2>/dev/null
rm -rf ~/Q-OPSEC ~/.config/qopsec ~/.cache/qopsec
```

Os containers gerenciados pelo orquestrador usam o label
`com.qopsec.managed-by=orchestrator`; para listar o que sobrou:

```bash
docker ps -a --filter label=com.qopsec.managed-by=orchestrator
```

---

## 10. Segurança

- `~/.config/qopsec/middleware.env` guarda as senhas de Redis e RabbitMQ com
  permissão `0600`. **Nunca** versione esse arquivo.
- Redis e RabbitMQ escutam apenas em `127.0.0.1`; o orquestrador recusa subir
  esses containers com bind em `0.0.0.0`.
- O Postgres do instalador usa `POSTGRES_PASSWORD=postgres` e o Mongo usa
  `daily/daily123`: são credenciais de desenvolvimento. Para exposição em rede,
  troque-as e mova para um secret store.
