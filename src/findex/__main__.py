from findex.cli import app

# Without this guard `python -m findex index --executor processes` would not work:
# every spawned worker process imports this module again and would start the CLI again.
if __name__ == "__main__":
    app(prog_name="findex")
