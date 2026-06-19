"""
vlm_caption_client - CLI tool for captioning images using a remote VLM via the OpenAI API.

Usage:
  python main.py --openai_api_key="0" --openai_api_base_url=http://127.0.0.1:8000/v1 \
    --model=cyburn/Qwopus3.6-35B-A3B-v1-PrismaSCOUT-Blackwell-NVFP4-BF16-vllm-4.75bits \
    --system_prompt=system_prompt_stable_diffusion_example.txt \
    --user_prompt=user_prompt_stable_diffusion.txt \
    --content_hint="photograph, girl" \
    --subject_name="g1rl" \
    --replace_newlines \
    --batch_size=8
"""

import asyncio
import os
import logging
import argparse
# imghdr was removed in Python 3.13; use PIL as fallback
try:
    import imghdr
except ImportError:
    imghdr = None
from datetime import datetime
from tqdm.asyncio import tqdm as async_tqdm

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vllm_client import VLLM_OpenAI_Captioner

# Data and output directories are relative to the project root (not src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def is_image_file(file_path):
    """Check if a file is an image using PIL."""
    from PIL import Image
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True
    except Exception:
        return False

def load_images(image_dir):
    """Walk the directory and collect image paths."""
    img_paths = []
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            file_path = os.path.join(root, file)
            if is_image_file(file_path):
                img_paths.append(file_path)
    img_paths.sort()
    logging.info(f"Found {len(img_paths)} images")
    return img_paths


def create_output_dir(output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)


async def process_all_images(model, img_paths, output_dir, args):
    """Process all images using async batch processing with semaphore."""
    semaphore = asyncio.Semaphore(args.batch_size)

    # Sync-first skip for images already processed
    to_process = []
    skipped_count = 0
    for path in img_paths:
        output_path = os.path.join(
            output_dir, os.path.splitext(os.path.basename(path))[0] + ".txt"
        )
        if os.path.exists(output_path):
            skipped_count += 1
        else:
            to_process.append(path)

    print(f"Skipping {skipped_count} already processed images. {len(to_process)} remaining.")

    async def task(img_path):
        async with semaphore:
            output_path = os.path.join(
                output_dir, os.path.splitext(os.path.basename(img_path))[0] + ".txt"
            )

            if os.path.exists(output_path):
                return "skipped"

            try:
                response = await model.caption_image_async(img_path)
                if args.replace_newlines:
                    response = response.replace("\n", " ")

                with open(output_path, "w") as f:
                    f.write(response)
                return "success"
            except Exception as e:
                logging.error(f"Failed {img_path}: {e}")
                return "failed"

    tasks = [task(path) for path in to_process]

    with async_tqdm(total=len(to_process), desc="Captioning Images", unit="img", smoothing=0.1) as pbar:
        for f in asyncio.as_completed(tasks):
            await f
            pbar.update(1)


def main(args):
    logging.basicConfig(level=logging.INFO)

    data_dir = os.path.join(PROJECT_ROOT, args.data_dir)
    image_dir = os.path.join(data_dir, args.image_dir)
    output_base_dir = os.path.join(PROJECT_ROOT, args.output_dir)

    # Process images
    img_paths = load_images(image_dir)

    # Load prompts
    with open(args.system_prompt, "r") as f:
        system_prompt_template = f.read()

    with open(args.user_prompt, "r") as f:
        user_prompt_template = f.read()

    if args.subject_name:
        subject_name_clause = f' using the name "{args.subject_name}"'
        subject_name_pose_clause = f' using the name "{args.subject_name}" where appropriate'
        subject_name_pronoun_clause = (
            f'When referring to the subject, always use the name "{args.subject_name}". '
            'Avoid the use of pronouns like "he", "she", or "they" where appropriate. Repeat the name when needed.'
        )
    else:
        subject_name_clause = ''
        subject_name_pose_clause = ''
        subject_name_pronoun_clause = ''

    system_prompt = system_prompt_template.format(
        subject_name_pronoun_clause=subject_name_pronoun_clause,
    )
    user_prompt = user_prompt_template.format(
        subject_name_clause=subject_name_clause,
        subject_name_pose_clause=subject_name_pose_clause,
    )
    if args.content_hint:
        user_prompt = f"{user_prompt}\nContent hint: {args.content_hint}"

    logging.info(f"System prompt: {system_prompt}")
    logging.info(f"User prompt: {user_prompt}")

    # Create the vLLM captioner
    model = VLLM_OpenAI_Captioner(
        openai_api_key=args.openai_api_key,
        openai_api_base_url=args.openai_api_base_url,
        model=args.model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        single_message_mode=args.single_message_mode,
    )

    output_dir = os.path.join(output_base_dir, model.checkpoint)
    create_output_dir(output_dir)

    if args.batch_size > 1:
        asyncio.run(process_all_images(model, img_paths, output_dir, args))
        return

    # Single-image processing (no batching)
    i = 0
    for img_path in img_paths:
        i = i + 1
        output_path = os.path.join(
            output_dir, os.path.splitext(os.path.basename(img_path))[0] + ".txt"
        )
        if os.path.exists(output_path):
            logging.info(f"Skipping {img_path}, output already exists")
            continue

        start_time = datetime.now()
        try:
            response = model.caption_image(img_path)
            with open(output_path, "w") as f:
                response = response.replace("\n", " ") if args.replace_newlines else response
                logging.info(f"Processed {img_path} : {response}")
                f.write(response)
        except Exception as e:
            logging.error(f"Error processing {img_path}: {e}")
            raise

        end_time = datetime.now()
        execution_time = end_time - start_time
        progress = (100 * i / float(len(img_paths)))
        logging.info(
            f"[{progress}%] Processed image in {execution_time.total_seconds()}s: {img_path}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Caption images using a remote VLM via the OpenAI API.")
    parser.add_argument(
        "--openai_api_key", type=str, help="API key for OpenAI API client", required=True
    )
    parser.add_argument(
        "--openai_api_base_url", type=str, help="Base URL for OpenAI API client", required=True
    )
    parser.add_argument(
        "--model", type=str, help="Model ID to use", required=True
    )
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (1 = sync mode)")
    parser.add_argument(
        "--system_prompt", type=str, default="system_prompt_example.txt", help="System prompt filename"
    )
    parser.add_argument(
        "--user_prompt", type=str, default="user_prompt_example.txt", help="User prompt filename"
    )
    parser.add_argument(
        "--subject_name", type=str, default="", help="Subject name"
    )
    parser.add_argument(
        "--content_hint", type=str, default="", help="Content hint for the captioner"
    )
    parser.add_argument(
        "--replace_newlines", action="store_true", help="Replace newline characters in output captions"
    )
    parser.add_argument(
        "--single_message_mode", action="store_true",
        help="Send system+user prompts as a single user message instead of separate system+user messages "
             "(useful for vLLM backends that do not support system messages with multimodal inputs)"
    )
    # Directories - all relative to the project root (where the script is run from)
    parser.add_argument(
        "--data_dir", type=str, default="data", help="Data directory (where prompt files live)"
    )
    parser.add_argument(
        "--image_dir", type=str, default="images", help="Images subdirectory (under --data_dir)"
    )
    parser.add_argument(
        "--output_dir", type=str, default="output", help="Output directory (where captions are written)"
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
