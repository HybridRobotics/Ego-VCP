import os
import pathlib
import git
import datetime

def store_full_git_diff(logdir, repositories) -> list:
    git_log_dir = os.path.join(logdir, "git")
    os.makedirs(git_log_dir, exist_ok=True)
    file_paths = []

    for repository_file_path in repositories:
        try:
            repo = git.Repo(repository_file_path, search_parent_directories=True)
        except Exception:
            print(f"Could not find git repository in {repository_file_path}. Skipping.")
            continue

        repo_name = pathlib.Path(repo.working_dir).name
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        diff_file_name = os.path.join(git_log_dir, f"{repo_name}_{timestamp}.diff")

        print(f"Storing full git diff for '{repo_name}' in: {diff_file_name}")
        with open(diff_file_name, "x", encoding="utf-8") as f:
            f.write(f"--- git status ---\n{repo.git.status()}\n\n")
            f.write(f"--- git commit HEAD ---\n{repo.head.commit.hexsha}\n\n")
            f.write(f"--- git diff --cached (staged changes) ---\n{repo.git.diff('--cached')}\n\n")
            f.write(f"--- git diff (unstaged changes) ---\n{repo.git.diff()}\n")

        file_paths.append(diff_file_name)

    return file_paths