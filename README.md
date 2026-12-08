# 在超算互联网海光 DCU 上跑通 Qwen4：llama.cpp 部署实录

我在[国家超算互联网平台（SCNet）](https://www.scnet.cn/ui/console/index.html#/notebook)领取到了一台 **50 小时免费使用的服务器**，用它跑通了 Qwen4 的 GGUF 模型和 GPU 推理。这台机器用的是国产海光 DCU，适配过程遇到了一些坑，把实际使用的环境、编译参数和排查过程分享出来。

**这次最关键的处理：编译 llama.cpp 时关闭 HIP Graphs：`-DGGML_HIP_GRAPHS=OFF`。** 在本次环境中，关闭它后，乱码和段错误问题得到解决。

> 记录日期：2026-12-09。免费时长是我这次领取到的权益，当前是否可领、资源规格和有效期以平台页面为准。本文适用于下列实测环境；没有验证其他 DCU、DTK 版本或所有 Qwen4 量化版本。

## 1. 服务器与镜像

创建 Notebook 时，我选择的镜像组合如下：

![平台镜像选项：PyTorch 2.9.0、Python 3.11、Ubuntu 22.04、DTK 26.04](assets/scnet-image-selection.png)

截图展示的是镜像选项。下面的硬件和运行时信息来自本次部署记录：

| 项目 | 本次环境 |
| --- | --- |
| 加速卡 | 海光 DCU BW，`gfx936`，64 GB 显存 |
| 系统 / Python | Ubuntu 22.04 / Python 3.11 |
| DTK / HIP | DTK 26.04 / HIP 6.3，安装目录 `/opt/dtk` |
| 预装 PyTorch | `2.9.0+das.opt1.dtk2604` |
| CPU | 系统显示 128 核，容器 CPU 时间配额相当于 15 核 |
| 内存 | 约 503 GB |
| 存储 | `/workspace` 约 1.8 TB；另有 `/root/private_data` 挂载目录 |
| 推理框架 | llama.cpp，HIP 后端 |
| 模型 | `Qwen4-35B-A3B-Uncensored-Heretic-v2`，`UD-Q5_K_XL` |

这里使用的是 **OS-Software 发布的第三方修改版 GGUF**，不是 Qwen 官方原始权重。部署经验主要围绕 DCU 与 llama.cpp，其他模型需要另行验证。

`/root/private_data` 在本次实例中是 NFS 挂载目录，但换实例后账号目录可能变化。重要文件请另做备份，不要默认跨实例保留。

## 2. 先确认环境

以下 Bash 命令在服务器终端执行。本次以 root 用户操作。

```bash
source /opt/dtk/env.sh
python3 -c 'import torch; print(torch.__version__); print(torch.cuda.is_available())'
cat /sys/fs/cgroup/cpu.max
```

本次 PyTorch 输出版本为 `2.9.0+das.opt1.dtk2604`，设备可用性为 `True`。这里沿用 PyTorch 的 `torch.cuda` API 名称，硬件仍是海光 DCU。

本次 `cpu.max` 为 `1500000 100000`，两数相除为 15，即约 15 核的 CPU 时间配额。线程数应参考实例实际限制；如果显示 `max`，表示该层没有设置此配额，还需结合平台规格判断。

llama.cpp 这条部署路线不依赖 PyTorch，也不需要安装 ComfyUI。保留镜像预装的 DCU 运行环境即可。

## 3. 编译 llama.cpp

```bash
apt-get update
apt-get install -y git cmake build-essential aria2 curl

cd /workspace
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
source /opt/dtk/env.sh

cmake -S . -B build \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS=gfx936 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_HIP_GRAPHS=OFF \
  -DCMAKE_HIP_FLAGS="--gpu-max-threads-per-block=512"

cmake --build build --config Release -j 15

# 保存自己这次使用的版本，方便之后排查
git rev-parse HEAD | tee build/llama-cpp-commit.txt
./build/bin/llama-server --version
```

参数说明：

- `GGML_HIP=ON`：启用 HIP 后端。
- `AMDGPU_TARGETS=gfx936`：本次设备的架构，换设备时先确认实际值。
- `GGML_HIP_GRAPHS=OFF`：本次解决乱码与段错误的关键设置。
- `CMAKE_HIP_FLAGS`：保留本次跑通时使用的编译参数，没有单独验证其必要性。
- `-j 15`：按本次 CPU 配额调整的编译并行度。原部署记录使用 `-j 100`，编译约 13 分钟；这里的并行度和耗时不能直接等同。

**版本边界：**原部署记录没有保留 llama.cpp 的 commit，因此本文不能提供精确锁定的成功版本。上面的命令会克隆执行时的默认分支；后续版本可能需要调整参数。上游 [HIP 构建说明](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#hip)及 [HIP CMake 配置](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-hip/CMakeLists.txt)可用于核对。

配置完成后，可确认关键开关已写入构建缓存：

```bash
grep -E '^(GGML_HIP|GGML_HIP_GRAPHS|AMDGPU_TARGETS|CMAKE_HIP_FLAGS):' build/CMakeCache.txt
```

其中 `GGML_HIP_GRAPHS` 应为 `OFF`。如果此前已经编译过，修改参数后要重新配置、编译，并重启新生成的服务程序。

## 4. 下载模型

模型来源：[OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF](https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF)。国内网络也可尝试 [HF 镜像](https://hf-mirror.com/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF)。

```bash
mkdir -p /root/private_data/models/llm/qwen4-35b
cd /root/private_data/models/llm/qwen4-35b

MODEL_BASE='https://hf-mirror.com/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF/resolve/main'

for part in 00001 00002; do
  file="Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-Q5_K_XL-${part}-of-00002.gguf"
  aria2c -x 8 -s 8 -k 1M -c -o "$file" "$MODEL_BASE/$file" || break
done

ls -lh *.gguf
```

**两个文件都要下载完整，并保持原文件名、放在同一目录。** 按该模型仓库说明，第一个是模型文件，第二个是 n-gram 表；启动时指定 `00001` 文件，由 llama.cpp 加载另一份文件。两份合计约 43.2 GB，下载前留足空间。

如果镜像不可用，可将 `MODEL_BASE` 中的 `hf-mirror.com` 换成 `huggingface.co`。下载出错时先解决错误，再启动服务；`ls` 只能查看文件，不能证明下载完整。

## 5. 启动与访问

先在服务器上以前台方式启动，方便直接观察加载日志：

```bash
cd /workspace/llama.cpp
source /opt/dtk/env.sh

./build/bin/llama-server \
  -m /root/private_data/models/llm/qwen4-35b/Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-Q5_K_XL-00001-of-00002.gguf \
  -ngl 99 -c 8192 -t 15 \
  --alias qwen4 \
  --host 127.0.0.1 --port 8080
```

这里使用本机监听地址，通过 SSH 隧道访问。另开一个**本地电脑终端**，把占位内容替换为平台给出的 SSH 信息：

```text
ssh -p <SSH端口> -N -L 8080:127.0.0.1:8080 <SSH用户名>@<SSH主机>
```

保持隧道窗口运行，即可在本地浏览器打开 `http://127.0.0.1:8080`，API Base URL 为 `http://127.0.0.1:8080/v1`。本地 8080 已被占用时，可将 `-L` 后第一个端口改为 18080，并相应修改访问地址。

也可以使用平台端口映射：将服务监听地址改成 `0.0.0.0`，按控制台映射访问；对外开放 API 时配置 `--api-key`。具体参数以当前 [llama-server 文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)为准。

### 验证 API

服务加载完成后，在服务器的另一个终端执行：

```bash
curl --fail --silent --show-error http://127.0.0.1:8080/health

curl --fail --silent --show-error http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":128}'
```

健康检查通过、接口能返回连贯文本后，再结合服务日志确认模型层已卸载到 GPU。本次使用 `-ngl 99`，实际卸载情况以日志为准。

### 后台运行

前台验证通过后先按 `Ctrl+C` 停止，再运行以下命令，避免重复占用端口和显存：

```bash
cd /workspace/llama.cpp
source /opt/dtk/env.sh

setsid nohup ./build/bin/llama-server \
  -m /root/private_data/models/llm/qwen4-35b/Qwen4-35B-A3B-Uncensored-Heretic-v2-UD-Q5_K_XL-00001-of-00002.gguf \
  -ngl 99 -c 8192 -t 15 \
  --alias qwen4 \
  --host 127.0.0.1 --port 8080 \
  > /root/llama_server.log 2>&1 </dev/null &

tail -n 80 /root/llama_server.log
```

## 6. 这次遇到的坑

### 输出 `////` 等乱码，随后段错误

原部署记录将问题定位到 HIP Graphs 路径，涉及 `hipGraphExecUpdate`。本次通过关闭 `GGML_HIP_GRAPHS`、重新编译解决。

这是这套环境中的排查结论，没有上游缺陷报告或最小复现证明所有 DTK 26.04 环境都存在同一问题。遇到相似症状时，可以把关闭 Graphs 作为排查起点。

### `-ngl 0` 之后仍不能排除 GPU 路径

本次记录中，单独设置 `-ngl 0` 没有解决问题。排查时可用 `--device none` 做 CPU 对照，而不是只凭卸载层数判断是否完全走 CPU。例如先停止正在运行的服务，再把启动参数中的 `-ngl 99` 替换为 `--device none -ngl 0`，保留 `-t 15`。

本次 CPU 对照能输出连贯文本，帮助缩小了问题范围；这并不能单独证明所有模型文件和全部算子都没有问题。

### CPU 显示 128 核，推理却非常慢

本次容器实际只有约 15 核时间配额。原记录中使用默认 128 线程时，CPU 路径曾慢到约 `0.06 token/s`。应按实例实际配额设置线程数，本次使用 `-t 15`。

### 日志里出现 launch bounds 警告

原记录出现过 `Launch params (512,1,1) are larger than launch bounds (256)`。本次最终跑通，但没有独立验证该警告的影响，不能据此把类似警告一概视为无害。保留完整日志，结合退出状态和实际输出排查。

## 7. 本次运行结果与验证范围

| 项目 | 原部署记录 |
| --- | --- |
| 量化 | UD-Q5_K_XL |
| 上下文设置 | 8192 |
| 生成速度 | 约 51 token/s |
| 预填充速度 | 约 120 token/s |
| 显存占用 | 约 26.4 GB / 64 GB |

这些数字来自本次部署记录，没有保留完整测试提示词、输入输出长度、并发条件和 llama.cpp commit，属于运行参考，不能作为严格基准或速度保证。

已跑通的是这套环境下的 **GGUF 文本生成与 GPU 推理**。视觉投影器 `mmproj` 没有测试，其他量化、其他 DCU 架构和其他镜像也未验证。本文发布整理时只做了文档与命令的静态检查，没有重新占用服务器复测。

如果你也在国产 DCU 上部署，可以在 Issues 中附上 DCU 架构、DTK 版本、llama.cpp commit、构建参数和去除敏感信息后的错误日志，方便一起补充。
