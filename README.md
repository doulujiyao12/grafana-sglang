# Grafana 推理业务监控

用 Docker Compose 部署独立的 Grafana 和 Prometheus。支持 SGLang 和 vLLM 的混合推理及 Prefill/Decode 分离部署。DeepInfer 可通过 JSONL exporter 接入离线跑分。

## 快速开始

需要 Linux、Docker Compose v2、Python 3.10+ 和 OpenSSL。默认容器镜像提供 `linux/amd64` 和 `linux/arm64` 版本。

1. 复制 `targets.example.json` 为 `targets.json`，把示例地址换成 Prometheus 部署主机可访问的实际指标地址。
2. 执行 `bash setup.sh`。脚本生成采集和看板配置、验证 Prometheus 配置并启动服务。
3. 打开 [推理业务指标监控](http://127.0.0.1:13030/d/inference-business-local)。首次登录使用 `admin`，初始密码由脚本生成并保存到部署目录的 `.env`。两项服务分别在回环地址监听 `13030` 和 `19090`。

若 Grafana 部署在远程 Linux 主机，可通过 SSH 转发后在本机打开看板：

```bash
ssh -o ExitOnForwardFailure=yes -N -L 13030:127.0.0.1:13030 user@monitor.example.org
```

### 推理指标接入

- **SGLang** 启动时加 `--enable-metrics`。
- **vLLM** 采集服务自带的 `/metrics`。
- 混合部署登记 `mixed`，P/D 分离分别登记 `prefill`、`decode`。同一次实验的两侧使用相同的 `cluster`、`taskid`、`service`、`engine`、`model`。每个指标端点登记一次，`gpus` 填该端点覆盖的实际卡数。
- `endpoint` 填 `host:port`。采集路径默认是 `/metrics`，可通过 `metrics_path` 修改。

编辑 `targets.json` 后执行 `bash reload-targets.sh`。在看板选择对应的 `service`，把 `pod_role` 设为 `All` 可同时看 P、D。面板「采集健康状态」显示 1 表示该端点抓取成功。

### DeepInfer 离线跑分

```bash
python3 deepinfer_exporter.py /path/to/d200.jsonl --gpus 64 --port 19120
```

将 exporter 登记为 `engine: deepinfer`。它从最新完整 JSONL 记录读取实际 D 吞吐、P90 TPOT 折算的每用户生成速率和 DSpark 接受长度，也支持已记录的 P new 吞吐。有同窗口的实际输入、命中计数时，还可展示 P 总输入与缓存命中率。

## 看板指标

- **Prefill** 以未缓存输入和含缓存总输入分别计算 TPM/P 卡，并展示输入 token 命中率。
- **Decode** 统计输出 TPM/D 卡，展示已采集的 TTFT、ITL、E2E 和引擎原生的请求级 TPOT。当前 SGLang 映射使用 ITL 直方图，vLLM 映射额外接入请求级 TPOT。
- **P/D 队列** 按后端展示 P 的 Bootstrap、Inflight，以及 D 的 Prealloc、Transfer。每个后端的 Waiting 和 Running 位于「运行中 / 排队」面板。SGLang 在每个 DP rank 内去重 TP 副本，再汇总各 DP rank，使用引擎上报的优先级总计。面板直接查询原始指标，仍保留的历史样本也按此口径计算。
- **投机解码与传输** 展示 DSpark 接受长度、KV 使用率与引擎支持的传输指标。

## 验证与迁移

运行 `python3 validate.py --fixture` 可检查 Grafana、Prometheus 数据源、P/D 队列相关查询与按角色归属的吞吐计算。样本验证使用独立的临时 Prometheus 容器。

更换部署主机时，复制源码并写入新的 `targets.json` 后运行 `bash setup.sh`。镜像版本可以用 `PROM_IMAGE` 和 `GRAFANA_IMAGE` 覆盖。历史指标和 Grafana 数据库各自保存在 Docker 卷中。
