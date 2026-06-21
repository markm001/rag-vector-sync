from pathlib import Path

def confirm(changed_files: list[Path]) -> bool:
    print("\nDetected modified files:")

    for file in changed_files:
        print(f"  - {file}")

    answer = input(
        "\nRebuild vector store? (y/n): "
    )

    return answer.lower() in ["y", "yes"]