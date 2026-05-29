"""
NLP Assignment 3 - Refactored Version (DialoGPT Chatbot)
Same output, different approach:
  Original : bare procedural while-loop with global state variables
  Refactored: encapsulated Chatbot class managing state internally
"""

!pip install transformers torch   # noqa: E401 (Jupyter magic)

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch


class DialoGPTChatbot:
    """
    Wraps DialoGPT model + tokenizer in a class so:
    - conversation history is encapsulated (not a global variable)
    - chat() can be reused or reset cleanly
    - exit keywords are configurable
    """

    EXIT_KEYWORDS = {"exit", "quit"}

    def __init__(self, model_name: str = "microsoft/DialoGPT-medium"):
        print("Loading model...")
        self.tokenizer    = AutoTokenizer.from_pretrained(model_name)
        self.model        = AutoModelForCausalLM.from_pretrained(model_name)
        self._history_ids = None          # encapsulated history
        print("Chatbot Ready!\n")

    # ── internal helpers ────────────────────────────────────────────────────

    def _encode_input(self, user_text: str) -> torch.Tensor:
        """Encode user text + EOS token, concatenate with history."""
        new_ids = self.tokenizer.encode(
            user_text + self.tokenizer.eos_token,
            return_tensors="pt"
        )
        if self._history_ids is not None:
            return torch.cat([self._history_ids, new_ids], dim=-1)
        return new_ids

    def _generate(self, bot_input: torch.Tensor) -> torch.Tensor:
        """Run model.generate() with sampling params — same as original."""
        return self.model.generate(
            bot_input,
            max_length=1000,
            pad_token_id=self.tokenizer.eos_token_id,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            temperature=0.75,
        )

    def _decode_response(self, full_ids: torch.Tensor, input_len: int) -> str:
        """Decode only the newly generated tokens."""
        return self.tokenizer.decode(
            full_ids[:, input_len:][0],
            skip_special_tokens=True
        )

    # ── public API ──────────────────────────────────────────────────────────

    def reply(self, user_text: str) -> str:
        """Return chatbot response for a single user turn."""
        bot_input            = self._encode_input(user_text)
        self._history_ids    = self._generate(bot_input)
        return self._decode_response(self._history_ids, bot_input.shape[-1])

    def reset(self):
        """Clear conversation history."""
        self._history_ids = None

    def run(self):
        """Interactive chat loop — same UX as original."""
        print("Chatbot: Hello! I am your AI assistant. How can I help you today?")

        while True:
            user_input = input("You: ")

            if user_input.lower() in self.EXIT_KEYWORDS:
                print("Chatbot: Goodbye! Have a great day.")
                break

            response = self.reply(user_input)
            print(f"Chatbot: {response}")


# ── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    bot = DialoGPTChatbot()
    bot.run()
