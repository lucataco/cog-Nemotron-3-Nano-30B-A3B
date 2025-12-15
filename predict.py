# Prediction interface for Cog ⚙️
# https://cog.run/python

import os
import time
import torch
import subprocess
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer
from cog import BasePredictor, Input, ConcatenateIterator
from threading import Thread

MODEL_PATH = "checkpoints"
MODEL_URL = "https://weights.replicate.delivery/default/NVIDIA/Nemotron-Nano-3-30B-A3B/model.tar"

def download_weights(url, dest):
    start = time.time()
    print("downloading url: ", url)
    print("downloading to: ", dest)
    subprocess.check_call(["pget", "-xf", url, dest], close_fds=False)
    print("downloading took: ", time.time() - start)

class Predictor(BasePredictor):
    def setup(self) -> None:
        """Load the model into memory to make running multiple predictions efficient"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        if not os.path.exists(MODEL_PATH):
            download_weights(MODEL_URL, MODEL_PATH)
        
        print(f"Loading tokenizer from {MODEL_PATH}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_PATH,
            trust_remote_code=True
        )
        
        print(f"Loading model from {MODEL_PATH}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        
        print("Model loaded successfully!")

    def predict(
        self,
        prompt: str = Input(
            description="Input prompt for the model"
        ),
        system_prompt: str = Input(
            description="System prompt to guide model behavior (optional)",
            default=""
        ),
        max_new_tokens: int = Input(
            description="Maximum number of tokens to generate",
            ge=1,
            le=8192,
            default=256
        ),
        temperature: float = Input(
            description="Temperature for sampling. Use 1.0 for reasoning tasks, 0.6 for tool calling",
            ge=0.0,
            le=2.0,
            default=1.0
        ),
        top_p: float = Input(
            description="Top-p (nucleus) sampling. Use 1.0 for reasoning tasks, 0.95 for tool calling",
            ge=0.0,
            le=1.0,
            default=1.0
        ),
        top_k: int = Input(
            description="Top-k sampling. Lower values make output more focused",
            ge=0,
            le=100,
            default=50
        ),
        repetition_penalty: float = Input(
            description="Penalty for repeating tokens. Higher values reduce repetition",
            ge=1.0,
            le=2.0,
            default=1.1
        ),
        enable_thinking: bool = Input(
            description="Enable reasoning/thinking mode for complex problems. Set to False for greedy search",
            default=True
        ),
    ) -> ConcatenateIterator[str]:
        """Run inference on the Nemotron-Nano-3-30B-A3B model"""
        
        # Prepare messages for chat template
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        # Apply chat template with thinking mode and tokenize
        tokenized_chat = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Set up streaming
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )
        
        generation_kwargs = {
            "input_ids": tokenized_chat,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
            "do_sample": temperature > 0 and enable_thinking,
            "eos_token_id": self.tokenizer.eos_token_id,
            "streamer": streamer,
        }
        
        # Use greedy search when reasoning is disabled
        if not enable_thinking:
            generation_kwargs["do_sample"] = False
            generation_kwargs["num_beams"] = 1
        
        # Start generation in a separate thread
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        # Stream the output
        for text in streamer:
            yield text
        
        thread.join()
