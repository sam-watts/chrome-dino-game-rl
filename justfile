recompile:
    uv pip compile -o requirements.txt requirements.in 
    uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu