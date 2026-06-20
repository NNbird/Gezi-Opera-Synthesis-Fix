# Gezi Opera Singing Synthesis Toolkit

![exp_results.png](./exp_results.png)
![model.png](./model.png)
![singer_info.png](./singer_info.png)

## 🌟 项目介绍

本项目是一个专注于歌剧演唱合成的工具包，特别为“葛子歌剧”（Gezi Opera）设计。它提供了一套完整的流程，从原始音频数据预处理（二值化）到模型训练，再到最终的歌声合成推理。项目旨在帮助研究人员和开发者快速构建、训练和部署高质量的歌声合成系统。

**主要特性：**

*   **数据二值化与预处理：** 强大的数据处理模块，支持音频、文本、音高信息（F0）、TextGrid等多种模态数据的对齐与二值化。
*   **灵活的配置系统：** 基于YAML的配置管理，方便用户调整模型参数、训练策略和数据处理流程。
*   **歌声合成推理：** 提供高效的模型推理接口，支持将文本输入转换为自然流畅的歌声输出。
*   **模块化设计：** 清晰的代码结构，便于理解、扩展和定制。
*   **多语言支持：** 内置中文（ZhBinarizer, zh_g2pM）和英文（en.py）文本处理器。

## 🚀 安装指南

本节将详细指导您如何设置项目环境并安装所有必要的依赖。我们强烈建议使用 [Conda](https://docs.conda.io/en/latest/miniconda.html) 创建独立的虚拟环境，以避免潜在的依赖冲突。

### 1. Conda 环境准备

请确保您的系统已安装 Conda (推荐使用 Miniconda)。

1.  **创建 Conda 虚拟环境：**
    打开终端或命令提示符，执行以下命令创建一个名为 `gezixi` 且 Python 版本为 3.8 的虚拟环境。

    ```bash
    conda create -n gezixi python=3.8
    ```

2.  **激活虚拟环境：**
    创建完成后，激活该环境。所有后续操作都应在该环境中进行。

    ```bash
    conda activate gezixi
    ```

### 2. 安装项目依赖

本项目依赖于一系列Python库。虽然项目中未提供 `requirements.txt` 文件，但根据代码分析，以下是推测出的核心依赖。您可能需要根据实际运行情况补充其他库。

1.  **准备 `requirements.txt` (如果存在请跳过此步):**
    在项目根目录下创建一个名为 `requirements.txt` 的文件，并添加以下内容：

    ```
    torch==1.10.0  # 建议使用CUDA版本，例如 torch==1.10.0+cu113
    torchaudio==0.10.0
    numpy>=1.20.0
    pandas>=1.3.0
    tqdm>=4.62.0
    PyYAML>=6.0
    resamplyzer>=0.1.0 # 可能拼写有误，实际应为resemblyzer
    pretty_midi>=0.2.9
    librosa>=0.8.1
    scipy>=1.7.0
    textgrid>=3.0
    matplotlib>=3.4.0
    g2p_en>=2.1.0 # 英文G2P
    jieba>=0.42.1 # 中文分词
    phonemizer>=3.2.1 # 音素化工具
    ```
    **注意：** `torch` 和 `torchaudio` 的版本应与您的CUDA版本兼容。例如，如果您使用CUDA 11.3，则应安装 `torch==1.10.0+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html`。请根据您的GPU型号和CUDA版本访问 PyTorch 官方网站获取正确的安装命令。

2.  **安装依赖：**
    在已激活的 `gezixi` 环境中，执行以下命令安装所有列出的依赖。

    ```bash
    pip install -r requirements.txt
    ```

    如果遇到任何安装问题，请检查您的网络连接或尝试更新 `pip`。

## 📂 项目与模型目录结构

本项目采用**双文件夹并列**的架构设计，以清晰地分离代码逻辑和训练好的模型权重。这种结构有助于版本控制和模型管理。

假设您的工作目录为 `parent_directory`，则其内部结构应如下所示：

```
parent_directory/
├── Gezi-Opera-Synthesis-master/  # 📂 **文件夹一：代码主工程**
│   ├── data_gen/                 # 数据生成和预处理模块 (包含 binarize.py, inference.py)
│   │   ├── singing/
│   │   │   ├── binarize.py       # 数据二值化入口
│   │   │   ├── gezixi_inference.py # 葛子歌剧推理入口
│   │   │   └── ...
│   │   ├── tts/
│   │   │   └── ...
│   │   └── ...
│   ├── tasks/                    # 训练、验证等任务定义
│   │   ├── ...
│   ├── usr/                      # 用户配置和脚本
│   │   ├── configs/              # 配置文件目录 (例如 gezixi.yaml)
│   │   │   ├── base.yaml
│   │   │   ├── fs2.yaml
│   │   │   ├── hifigan.yaml
│   │   │   └── gezixi.yaml       # 核心配置文件 (示例)
│   │   └── ...
│   ├── utils/                    # 通用工具函数
│   ├── vocoders/                 # 声码器实现
│   ├── web_flask/                # (可选) Web UI 接口
│   ├── ApplyForm.txt             # 申请表或其他文档
│   ├── README.md                 # 本文件
│   ├── phone_set.json            # 音素集定义
│   ├── spk_map.json              # 说话人映射
│   │   └── ...
│   └── ...                       # 其他代码文件和目录
└── models/                       # 📂 **文件夹二：独立的模型权重存放目录**
    ├── Gezi_Opera_Singing_Synthesis/  # 建议按模型名称或项目名称创建子目录
    │   ├── model_ckpt_steps_400000.ckpt # 训练好的模型权重文件
    │   ├── latest_model.ckpt
    │   └── ...
    └── other_models/             # 其他模型的权重文件
        └── ...
```

**说明：**

*   **`Gezi-Opera-Synthesis-master/`**: 这是您从代码仓库克隆或下载下来的主项目代码文件夹。它包含了所有的源代码、配置文件和脚本。
*   **`models/`**: 这是一个**独立于代码仓库**的文件夹，与 `Gezi-Opera-Synthesis-master/` 处于**同一父级目录**下。所有训练好的模型权重文件（例如 `.ckpt` 文件）都应该存放在此目录中。这样做的好处是：
    *   **方便管理：** 模型文件通常较大，与代码分离可以使代码仓库保持轻量。
    *   **灵活切换：** 您可以轻松地切换不同的模型版本进行测试，而无需修改代码。
    *   **数据安全：** 避免在版本控制中意外提交大型二进制文件。

**请务必按照上述结构组织您的文件，尤其是在进行模型推理时，程序会尝试从 `models/` 目录加载权重。**

### 数据集存放结构

数据集应存放在 `Gezi-Opera-Synthesis-master/data/processed/` 目录下。具体的结构会根据数据二值化的需求而定，通常建议按说话人（或歌手）进行组织。

以下是一个推荐的数据集结构示例：

```
Gezi-Opera-Synthesis-master/
├── data/
│   └── processed/
│       ├── gezixi_singer_A/      # 歌手 A 的数据目录
│       │   ├── wavs/             # 原始音频文件
│       │   │   ├── song01.wav
│       │   │   ├── song02.wav
│       │   │   └── ...
│       │   ├── textgrids/        # TextGrid 文件 (音素对齐信息)
│       │   │   ├── song01.TextGrid
│       │   │   ├── song02.TextGrid
│       │   │   └── ...
│       │   ├── transcripts.txt   # 文本转录文件 (可选, 包含歌词)
│       │   └── ...
│       ├── gezixi_singer_B/      # 歌手 B 的数据目录
│       │   ├── wavs/
│       │   ├── textgrids/
│       │   └── ...
│       └── ...
└── ...
```

**说明：**

*   `data/processed/`：这是所有预处理后数据集的根目录。
*   `gezixi_singer_A/`：每个歌手（或说话人）应该有一个独立的子目录。
*   `wavs/`：存放该歌手的所有原始 `.wav` 音频文件。
*   `textgrids/`：存放与 `wavs` 文件对应的 `.TextGrid` 文件，其中包含了音素级别的对齐信息。这些文件通常通过外部工具（如MFA, Montreal Forced Aligner）生成。

## ⚙️ 关键参数设定与配置指南

本项目通过 YAML 配置文件管理所有参数，这使得配置过程直观且易于修改。核心配置文件通常位于 `usr/configs/` 目录下，例如 `usr/configs/gezixi.yaml`。在开始训练或推理之前，请务必仔细阅读并根据您的需求调整这些参数。

以下是一些关键参数的详细解释和修改建议：

### 1. 配置文件路径

在运行任何脚本时，您通常需要通过 `hparams` 参数指定配置文件。例如：

```bash
# 示例：指定gezixi.yaml作为配置文件
python data_gen/singing/binarize.py --hparams usr/configs/gezixi.yaml
```

### 2. `batch_size` (批处理大小)

*   **路径：** 通常在模型训练相关的配置文件中，例如 `fs2.yaml` 或主配置文件 `gezixi.yaml` 中。
*   **作用：** `batch_size` 决定了模型在每次参数更新时处理的数据样本数量。较大的 `batch_size` 通常能提高训练效率，但在显存受限时可能导致内存溢出。
*   **修改建议：**
    *   **对于 8GB 显存的显卡用户：** 如果您遇到 `CUDA out of memory` 错误，请尝试将 `batch_size` 的值减小到 `8` 或 `16`。
    *   **默认值：** 默认值可能较高 (例如 32 或 64)。请根据您的显卡显存大小进行调整。
    *   **示例：**
        ```yaml
        # usr/configs/gezixi.yaml (或相关训练配置)
        train:
          batch_size: 16 # 调整为适合您显存的值
        ```

### 3. `f0_min` 和 `f0_max` (基频范围)

*   **路径：** 通常在数据预处理或模型参数相关的配置文件中，例如 `base.yaml` 或主配置文件 `gezixi.yaml`。
*   **作用：** 这两个参数定义了模型处理和生成F0（基频）的最小和最大范围。F0 是声音音高的核心指标。
*   **修改建议：**
    *   **对合成效果的巨大影响：** 正确设置 `f0_min` 和 `f0_max` 对歌声合成的音高对齐和自然度至关重要。
    *   **男女歌手的差异：**
        *   **男性歌手：** F0 范围通常较低，例如 `f0_min: 50`, `f0_max: 250`。
        *   **女性歌手：** F0 范围通常较高，例如 `f0_min: 80`, `f0_max: 600`。
    *   **混合数据集：** 如果您的数据集包含男女歌手，您可能需要设置一个覆盖两者范围的更大区间，或者为不同歌手使用不同的配置。
    *   **示例：**
        ```yaml
        # usr/configs/gezixi.yaml (或相关数据处理配置)
        binarization_args:
          f0_min: 70  # 调整为适合您的歌手音高范围
          f0_max: 500 # 调整为适合您的歌手音高范围
        ```
    *   **如何确定：** 您可以通过分析您的数据集音频（例如使用 `librosa` 或其他音频分析工具）来统计F0的分布范围，从而设定更准确的 `f0_min` 和 `f0_max`。

### 4. 其他重要参数

*   **`processed_data_dir`**: 指定预处理数据存放的根目录，通常默认为 `data/processed`。
*   **`exp_name`**: 实验名称，用于区分不同的训练任务和保存模型。
*   **`num_workers`**: 数据加载器的工作进程数，影响数据加载速度。通常设置为 CPU 核心数减一。
*   **`arch`**: 模型架构类型，例如 `fastspeech2`。
*   **`vocoder`**: 声码器类型，用于将梅尔谱图转换为波形，例如 `hifigan` 或 `pwg`。

**在修改任何配置文件后，请确保保存文件，并在运行脚本时正确引用它们。**

## 🚀 快速开始

本节将引导您完成从数据二值化到模型训练、推理以及本地Web UI启动的整个流程。请确保您已按照“安装指南”和“项目与模型目录结构”完成了环境准备和文件组织。

### 0. 激活 Conda 环境

在开始之前，请务必激活您的 Conda 虚拟环境：

```bash
conda activate gezixi
```

### 1. 数据二值化预处理

此步骤将原始音频数据（wav）、文本和音高信息（TextGrid）处理成模型可直接使用的二进制格式。

*   **命令：**
    ```bash
    python data_gen/singing/binarize.py --hparams usr/configs/gezixi.yaml
    ```
*   **功用解释：**
    *   该脚本会读取 `usr/configs/gezixi.yaml` 中配置的数据路径和处理参数。
    *   它会遍历您在 `data/processed/` 中组织的数据集，提取特征（如F0、梅尔谱图、音素序列），并将其转换为二进制文件（通常是 `.npy` 或 `.bin`），供模型训练使用。
    *   二值化过程还会生成训练、验证和测试集的分裂信息。
*   **运行示例：**
    ```bash
    # (在 gezixi Conda 环境中)
    python Gezi-Opera-Synthesis-master/data_gen/singing/binarize.py --hparams Gezi-Opera-Synthesis-master/usr/configs/gezixi.yaml
    ```
    您将看到进度条显示数据处理的进度。处理完成后，会在 `data/binary/` 目录下生成相应的二进制文件。

### 2. 模型训练

完成数据二值化后，您可以开始训练您的歌声合成模型。

*   **命令：** (假设训练入口文件为 `tasks/run.py`，具体文件名可能因项目而异)
    ```bash
    python tasks/run.py --config usr/configs/gezixi.yaml --exp_name GeziSingingModel --reset
    ```
*   **功用解释：**
    *   `tasks/run.py` 是训练任务的入口脚本。
    *   `--config usr/configs/gezixi.yaml`：指定用于训练的配置文件。
    *   `--exp_name GeziSingingModel`：为本次实验指定一个名称，训练日志和模型权重将保存在 `checkpoints/GeziSingingModel/` 目录下。
    *   `--reset`：可选参数，如果指定，将清除之前的训练状态并从头开始训练。
*   **运行示例：**
    ```bash
    # (在 gezixi Conda 环境中)
    python Gezi-Opera-Synthesis-master/tasks/run.py --config Gezi-Opera-Synthesis-master/usr/configs/gezixi.yaml --exp_name GeziSingingModel --reset
    ```
    训练过程将输出日志到控制台，并定期保存模型检查点 (`.ckpt` 文件) 到 `checkpoints/GeziSingingModel/` 目录。请确保此目录位于 `Gezi-Opera-Synthesis-master/` 内部，或者您已配置为保存到 `models/` 目录。

### 3. 模型推理

训练好的模型可以用于将新的文本转换为歌声。

*   **命令：**
    ```bash
    python data_gen/singing/gezixi_inference.py --hparams usr/configs/gezixi.yaml --ckpt models/Gezi_Opera_Singing_Synthesis/model_ckpt_steps_400000.ckpt --txt "你好，世界！" --output_dir output_audios --name "test_song"
    ```
*   **功用解释：**
    *   `data_gen/singing/gezixi_inference.py` 是葛子歌剧推理的入口脚本。
    *   `--hparams usr/configs/gezixi.yaml`：指定推理所使用的配置文件。
    *   `--ckpt models/Gezi_Opera_Singing_Synthesis/model_ckpt_steps_400000.ckpt`：**非常重要！** 指定要加载的模型权重文件路径。请确保这个路径与您在“项目与模型目录结构”中建立的 `models/` 文件夹结构相符。
    *   `--txt "你好，世界！"`：要合成的文本内容。
    *   `--output_dir output_audios`：指定合成音频的输出目录。
    *   `--name "test_song"`：指定输出音频文件的名称。
*   **运行示例：**
    ```bash
    # (在 gezixi Conda 环境中)
    python Gezi-Opera-Synthesis-master/data_gen/singing/gezixi_inference.py \
        --hparams Gezi-Opera-Synthesis-master/usr/configs/gezixi.yaml \
        --ckpt ../models/Gezi_Opera_Singing_Synthesis/model_ckpt_steps_400000.ckpt \
        --txt "花开花落，又是一年春。" \
        --output_dir Gezi-Opera-Synthesis-master/output_audios \
        --name "huakaihualuo"
    ```
    推理完成后，您将在 `Gezi-Opera-Synthesis-master/output_audios/` 目录下找到生成的 `.wav` 音频文件。

### 4. Flask Web UI 本地启动 (如果存在)

如果本项目包含一个基于 Flask 的Web用户界面，您可以按照以下方式启动它。

*   **命令：** (假设Web UI入口文件为 `web_flask/app.py`)
    ```bash
    python web_flask/app.py --hparams usr/configs/gezixi.yaml --ckpt models/Gezi_Opera_Singing_Synthesis/model_ckpt_steps_400000.ckpt
    ```
*   **功用解释：**
    *   `web_flask/app.py` 是Flask Web应用的入口脚本。
    *   它会加载指定的模型权重和配置文件，提供一个简单的网页界面进行歌声合成。
*   **运行示例：**
    ```bash
    # (在 gezixi Conda 环境中)
    python Gezi-Opera-Synthesis-master/web_flask/app.py \
        --hparams Gezi-Opera-Synthesis-master/usr/configs/gezixi.yaml \
        --ckpt ../models/Gezi_Opera_Singing_Synthesis/model_ckpt_steps_400000.ckpt
    ```
    成功启动后，您将在控制台看到类似 `* Running on http://127.0.0.1:5000/ (Press CTRL+C to quit)` 的输出。在浏览器中访问该地址即可使用Web界面。

## 📖 API 文档

本项目提供命令行接口 (`CLI`) 进行数据处理、训练和推理。主要的 API 入口点如下：

*   **数据二值化：**
    *   `data_gen/singing/binarize.py`
    *   **用途：** 负责将原始音频和文本数据转换为模型可用的二进制格式。
    *   **参数：** 主要通过 `--hparams` 参数指定配置文件，配置文件中定义了数据源、处理方式等。
    *   **示例：** 请参考“快速开始”中的“数据二值化预处理”部分。

*   **歌声合成推理：**
    *   `data_gen/singing/gezixi_inference.py`
    *   **用途：** 使用训练好的模型进行歌声合成。
    *   **参数：**
        *   `--hparams <config_path>`: 配置文件路径。
        *   `--ckpt <model_checkpoint_path>`: 模型权重文件路径。
        *   `--txt <input_text>`: 要合成的文本。
        *   `--output_dir <output_directory>`: 输出音频的目录。
        *   `--name <output_filename>`: 输出音频的文件名。
        *   其他参数可能包括 `--spk_id` (说话人ID), `--ref_audio` (参考音频用于声学特征提取) 等，具体请查看脚本内部的 `argparse` 定义。
    *   **返回值：** 生成的 `.wav` 音频文件将保存到 `--output_dir` 指定的目录。
    *   **示例：** 请参考“快速开始”中的“模型推理”部分。

*   **Web UI 接口 (如果存在)：**
    *   `web_flask/app.py`
    *   **用途：** 提供一个基于Web的交互界面，方便用户进行歌声合成。
    *   **参数：** 与推理脚本类似，需要指定配置文件和模型权重。
    *   **接口：** 通常会提供一个表单，用户输入文本后点击按钮即可生成音频。

详细的参数说明和使用方法，请查阅各个脚本文件顶部的注释或 `argparse` 部分。

## 🤝 贡献指南

我们非常欢迎社区的贡献，无论是代码改进、文档完善、Bug 报告还是新功能建议。请遵循以下指南来贡献您的力量：

1.  **Fork 项目：** 首先，请将本项目 Fork 到您的 GitHub 账户。
2.  **克隆仓库：** 将您 Fork 后的仓库克隆到本地。
    ```bash
    git clone https://github.com/YourUsername/Gezi-Opera-Synthesis-master.git
    cd Gezi-Opera-Synthesis-master
    ```
3.  **创建新分支：** 为您的贡献创建一个新的分支，例如 `feature/add-new-model` 或 `bugfix/fix-binarization-error`。
    ```bash
    git checkout -b your-feature-branch
    ```
4.  **进行更改：** 在新分支上进行您的代码修改、功能开发或文档编写。
5.  **提交更改：** 提交您的更改，并编写清晰的提交信息。
    ```bash
    git add .
    git commit -m "feat: Add new feature X"
    ```
6.  **推送到远程仓库：** 将您的分支推送到您的 GitHub 仓库。
    ```bash
    git push origin your-feature-branch
    ```
7.  **创建 Pull Request (PR)：** 前往您的 GitHub 仓库页面，创建一个 Pull Request 到本项目的 `main` 分支。请详细描述您的更改内容、目的以及任何相关的截图或测试结果。

**Bug 报告与功能请求：**

*   如果您发现任何 Bug，请在项目的 [Issues](https://github.com/YourUsername/Gezi-Opera-Synthesis-master/issues) 页面提交一个 Bug 报告。请提供详细的复现步骤、错误信息和您的环境配置。
*   如果您有任何功能请求或改进建议，也欢迎在 [Issues](https://github.com/YourUsername/Gezi-Opera-Synthesis-master/issues) 页面提出。

## 📄 许可证

本项目目前**未指定**明确的开源许可证。

**建议：** 为了促进项目的开放性和社区参与，建议项目维护者尽快选择一个合适的开源许可证，例如 MIT License 或 Apache 2.0 License。这有助于明确使用者和贡献者的权利与义务。

## ❓ 常见问题 (FAQ)

**Q: 如何安装依赖？**
A: 请参考上面的 [安装指南](#-安装指南) 章节，其中详细说明了如何创建 Conda 虚拟环境并安装所有依赖。

**Q: 支持哪些操作系统？**
A: 本项目主要使用 Python 开发，因此理论上支持所有主流操作系统，包括 Windows, macOS 和 Linux。只要您能安装 Python 和 Conda，并配置好相应的环境，即可运行本项目。

**Q: 如何贡献代码？**
A: 请阅读上面的 [贡献指南](#-贡献指南) 章节。我们鼓励您通过提交 Pull Request 来贡献代码、修复 Bug 或提出新功能。您也可以在项目的 [Issues](https://github.com/YourUsername/Gezi-Opera-Synthesis-master/issues) 页面提出问题或建议。