"""Download the public Qwen model used by the shared answer scorer."""

from huggingface_hub import snapshot_download


if __name__ == "__main__":
    path = snapshot_download(
        "Qwen/Qwen2.5-1.5B-Instruct",
        local_dir="D:/Models/Qwen2.5-1.5B-Instruct",
        ignore_patterns=["*.md", ".gitattributes"],
    )
    print(path)
