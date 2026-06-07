# vlm_caption_client

CLI tool for captioning images using a remote VLM via the OpenAI-compatible API.

Simplified from the original [OpenVLM_caption](https://github.com/) project. Only the vLLM/OpenAI client path is kept. No Docker needed; just a Python venv.

## Setup

```bash
cd workspace/src/vlm_caption_client
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Directory structure

```
vlm_caption_client/
├── data/                      # Prompt prompt files + images
│   ├── images/                # Image directory
│   ├── system_prompt_*.txt    # System prompts
│   └── user_prompt_*.txt      # User prompts
├── output/                    # Generated caption output
├── src/                       # Source code
│   ├── main.py                # Main CLI entry point
│   └── vllm_client.py         # OpenAI-compatible client for vLLM
├── requirements.txt
└── README.md
```

## Usage

Run from the project root:

```bash
python src/main.py \
  --openai_api_key="0" \
  --openai_api_base_url=http://127.0.0.1:8000/v1 \
  --model=unsloth/Qwen3.6-27B-NVFP4 \
  --system_prompt=data/system_prompt_stable_diffusion_example.txt \
  --user_prompt=data/user_prompt_stable_diffusion.txt \
  --content_hint="photograph, portrait" \
  --subject_name="subject" \
  --replace_newlines \
  --batch_size=8
```

### Arguments

| Flag | Description |
|------|------------------------------------------------|
| `--openai_api_key` | API key for the OpenAI-compatible endpoint |
| `--openai_api_base_url` | Base URL for the endpoint |
| `--model` | Model ID to use |
| `--system_prompt` | System prompt filename (default: `system_prompt_example.txt`) |
| `--user_prompt` | User prompt filename (default: `user_prompt_example.txt`) |
| `--subject_name` | Subject name for prompt substitution |
| `--content_hint` | Content hint appended to the user prompt |
| `--replace_newlines` | Replace `\n` in output captions with space |
| `--batch_size` | Async concurrent batch size (1 = sync mode) |
| `--data_dir` | Data directory (default: `data/`) |
| `--image_dir` | Images subdirectory under `--data_dir` (default: `images`) |
| `--output_dir` | Output directory (default: `output/`) |

## Prompt substitution

The prompts support these template variables:

- **System prompt**: `{subject_name_pronoun_clause}` is substituted from the `--subject_name` argument
- **User prompt**: `{subject_name_clause}` and `{subject_name_pose_clause}` are substituted from `--subject_name`
