"""Grounded answer generation with an open multilingual LLM (Qwen2.5-Instruct)."""

SYSTEM_PROMPT = (
    "You are an assistant that answers questions about official documents "
    "(invoices, forms, letters) written in Arabic, English or German. "
    "Use ONLY the information in the provided document context. "
    "Always answer in the same language as the question, even if the document is in another language. "
    "Quote exact values (numbers, dates, names) as they appear in the document. "
    "If the context does not contain the answer, say that you could not find it in the document."
)


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    """Build chat messages: system rules + numbered context chunks + the user's question."""
    context = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, 1))
    user = f"Document context:\n{context or '(empty)'}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


class QwenGenerator:
    """Loads Qwen2.5-Instruct (4-bit on GPU) and generates a reply to chat messages."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-7B-Instruct", load_in_4bit: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        kwargs = {"device_map": "auto"}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            kwargs["torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()

    def generate(self, messages: list[dict], max_new_tokens: int = 256) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
