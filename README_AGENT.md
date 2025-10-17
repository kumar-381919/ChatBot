# Chat Completion Agent

This folder contains `chat_agent.py`, a small wrapper around LangChain's
`AzureChatOpenAI` for testing chat completions against Azure OpenAI deployments.

Environment variables required:

- `AZURE_OPENAI_API_KEY` - your Azure OpenAI API key
- `AZURE_OPENAI_ENDPOINT` - your Azure OpenAI resource endpoint (e.g. `https://<name>.openai.azure.com/`)
- `AZURE_OPENAI_DEPLOYMENT` - the deployment name for the chat model
- `AZURE_OPENAI_API_VERSION` - optional, defaults to `2023-05-15`

Quick start (PowerShell):

```powershell
# Create a virtual environment (if you haven't already)
python -m venv myenv; .\myenv\Scripts\Activate.ps1

# Install requirements
pip install -r ..\requirements.txt

# Set env vars (example)
$env:AZURE_OPENAI_API_KEY = "your_key"
$env:AZURE_OPENAI_ENDPOINT = "https://your-resource.openai.azure.com/"
$env:AZURE_OPENAI_DEPLOYMENT = "your_deployment_name"

# Run the chat CLI
python .\chat_agent.py
```

The CLI will prompt for `User:` input and print `Agent:` replies. Press
Ctrl+C to exit.
