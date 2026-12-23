# 用 CodingDINO 重建 PhyCoVE 源视频

默认只读取 `data/PhyCoVE/` 和 `data/PhyCoVE/real/` 中的源视频。每个场景只做一次重建，合计 90 段仿真和 20 段实拍。模型看到带时间戳的源视频帧，不读取编辑指令、目标视频、仿真轨迹或物理参数。

流程使用 [Skywalker0410/CodingDINO](https://huggingface.co/Skywalker0410/CodingDINO) 的单轮生成方式，采用项目自己的提示词和浏览器驱动，沿用 [video2threejs 的时间接口](https://github.com/Skywalker-yqz/CodingDINO/blob/main/research/vision2code_agentic_rl/configs/harness/task_prompts.yaml)。模型生成 Three.js 场景、材质、相机和运动函数。这里评估视觉重建，运动可以由解析动画或关键帧实现，不能据此认定恢复了真实物理参数。这个流程不调用 H3，也不需要 OpenHands。

## 准备环境

在项目根目录使用现有的 `.venv/bin/python`，或通过 `PYTHON` 指向已装 `requirements.txt` 的解释器。GPU 节点需提供 Linux、浏览器系统依赖和与 vLLM 兼容的 NVIDIA 驱动。首次安装和小批量预览可以连在一起执行，安装失败时会停在安装步骤。

```bash
bash scripts/setup_codingdino.sh && bash scripts/run_codingdino_8gpu.sh --limit 8
```

脚本优先复用可用的 Node.js 20+ 和 npm。缺少任一项时，脚本会用 `curl` 下载 [Node.js 22 的 Linux 发行包](https://nodejs.org/dist/latest-v22.x/)，用 `sha256sum` 检查后解压到 `.codingdino-web/node/`。启动时自动查找该目录，换终端也不需要修改 PATH。可用 `NODE_DIST_BASE` 指定与 `https://nodejs.org/dist` 目录结构相同的镜像。指定 `NODE_BIN` 或 `NPM_BIN` 会优先使用自定义配置。

脚本把 Playwright、Chromium 和 Three.js 装到 `.codingdino-web/`，把 vLLM 装到 `.venv-codingdino/`。如果系统同时缺少 uv 和 Python 3.13，安装脚本通过主环境的 pip 将 uv 装入 `.codingdino-web/bootstrap/`，再用 uv 准备 Python 3.13。模型默认在第一次启动 vLLM 时从 Hugging Face 加载。离线节点可设置 `CODINGDINO_MODEL=/path/to/CodingDINO` 指向完整模型目录。已有 vLLM 时设置 `VLLM_BIN` 指向可执行文件，只需安装浏览器环境。

```bash
bash scripts/setup_codingdino.sh --web-only
```

浏览器使用 SwiftShader 和 [Chromium 沙箱](https://playwright.dev/docs/api/class-browsertype#browser-type-launch)。节点需要允许浏览器使用用户命名空间。以 root 启动时，浏览器驱动在启动 Chromium 前切到 UID/GID 65534，因此该用户需要能读取和执行浏览器环境。如果项目目录对它不可达，可在安装和运行时把 `CODINGDINO_RUNTIME` 指向允许访问的公共依赖目录。不要在登录了个人账号的浏览器中直接打开模型生成的 HTML。

### Chromium 缺少 NSS 或 NSPR

启动器会在加载模型和更新结果页前，用一帧测试 Chromium、WebGL2、Three.js 和 FFmpeg。若系统缺少 `libnspr4.so`、`libnss3.so` 等库，浏览器驱动会尝试从项目的 `.venv-sam3d/lib` 加载这些依赖。只为降权后的浏览器进程引入筛选后的动态库，不改变 vLLM 的环境。若依赖在其他位置，可将 `CODINGDINO_BROWSER_LIBS` 设为包含这两套库的目录。

如果之前的 8 个样本已写出 `scene.html.txt`，用以下命令仅补渲染，无需重启模型。

```bash
bash scripts/run_codingdino_8gpu.sh --limit 8 --render-only
```

正常续跑时，若上次错误为 `browserType.launch` 且输入、配置和场景代码未变，程序也会复用已有代码。需要强制重新生成时使用 `--overwrite`。

## 八卡运行

```bash
# 小规模预览，交替选择仿真和实拍
bash scripts/run_codingdino_8gpu.sh --limit 8

# 复用已完成的样本，补齐 PhyCoVE
bash scripts/run_codingdino_8gpu.sh

# 也可以单独跑实拍子集
bash scripts/run_codingdino_8gpu.sh --subset real --out outputs/codingdino_real
```

默认使用 `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，按可见顺序分配两个 TP4 实例，端口为 18200、18201。每个实例最多同时处理 4 个请求，共用 2 个渲染槽。可通过 `--devices`、`--tp`、`--port`、`--concurrency` 和 `--renderers` 调整。使用已有服务时传 `--endpoint http://127.0.0.1:8000/v1 --served-name CodingDINO`，此时脚本不会启动本地模型。服务将收到选中的源视频帧。

默认均匀抽取 16 帧，包含首尾。渲染时按原片时长逐帧调用 `window.__VISION2CODE_SET_TIME__(seconds)`，输出 24 fps，长边 768 像素。可用 `--samples`、`--fps`、`--edge` 调整。增加抽帧数时需给 `--context` 留足输入和输出空间。合成对比视频时保留画幅并补边。输出不含音频。

## 浏览与修改

用浏览器打开 `outputs/codingdino_phycove/index.html`，可在对比视频和独立渲染之间切换。每完成一个样本就会更新页面和 `manifest.json`，运行中刷新即可查看。每次索引只显示当前选中的样本，其他样本文件保留。

| 样本目录中的文件 | 用途 |
| --- | --- |
| `scene.html.txt` | 可编辑的 Three.js HTML 源码，使用文本后缀避免直接执行 |
| `render.mp4` | 不带标题和标签的单路重建视频 |
| `comparison.mp4`、`poster.jpg` | 左侧原片、右侧重建的同步对比和预览图 |
| `result.json` | 源文件、时间戳、生成配置、状态及错误信息 |
| `response-*.txt`、`render-error-*.txt` | 模型回答和失败时的渲染诊断 |

例如，修改 `outputs/codingdino_phycove/phycove/simulation/apple_drop_kitchen_basin/scene.html.txt` 后可单独重渲染，不加载模型。

```bash
bash scripts/run_codingdino_8gpu.sh --render-only --sample-id apple_drop_kitchen_basin
```

代码格式错误或渲染失败时，默认把诊断交给模型重新生成一次。使用 `--repairs 0` 可限制为严格单次生成。批处理会记录失败并继续，最终有失败则以非零状态退出。重复相同命令会跳过配置和代码未变且产物齐全的成功样本。手动修改代码后先使用 `--render-only`，避免普通生成覆盖修改。需要重新生成全部选中样本时使用 `--overwrite`。
