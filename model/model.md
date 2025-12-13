2. Download base model:<br>
- Go to [https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
- Register and apply for access. After you get the access,
- Go to[https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) build a new token
- Open this folder `cd D:\Projects\YourRepo\model`
- Use Hugging Face CLI command 
  - `pip install huggingface_hub`
  - `huggingface-cli login  # new token`
  - `huggingface-cli download meta-llama/Meta-Llama-3-8B-Instruct --include "original/*" --local-dir Meta-Llama-3-8B-Instruct`
  - Waiting for download and you should see the whole model[img.png](img.png)