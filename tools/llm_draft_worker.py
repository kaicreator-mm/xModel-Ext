"""Isolated offline draft generator; only JSON proposals, never an execution request."""
import argparse
import json
import sys


def parse_generated_proposal(text):
    if text.lstrip().startswith("["):
        raise SystemExit("proposal must be an object")
    start = text.find("{")
    if start < 0:
        raise SystemExit("model did not return a JSON object")
    proposal, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(proposal, dict):
        raise SystemExit("proposal must be an object")
    return proposal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    request = json.load(sys.stdin)
    if request.get("schema") != "xmodel.r6.llm-draft-request.v1" or not isinstance(request.get("text"), str):
        raise SystemExit("invalid draft request")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, trust_remote_code=False).eval()
    prompt = (
        "Return only one JSON object with keys goal (string) and suggested_steps (array of short strings). "
        "This is a draft for a model-specialization workbench, never an instruction to execute training. "
        "Do not include shell commands, credentials, absolute paths or run flags.\n"
        f"Intent: {request.get('intent')}\nUser goal: {request['text']}\nJSON:"
    )
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=request["max_new_tokens"],
                                eos_token_id=tokenizer.eos_token_id,
                                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    generated = output[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    proposal = parse_generated_proposal(text)
    print(json.dumps({"schema": "xmodel.r6.llm-draft-response.v1", "proposal": proposal}, ensure_ascii=False))


if __name__ == "__main__":
    main()
