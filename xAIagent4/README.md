# xAIagent4

A chest X-ray explainability agent that connects the CXR-LLaVA v2 attribution pipeline to a FastAPI service and a Streamlit interface. The API exposes pipeline runs, finding explanations, chat, and aggregate population statistics. [Architecture and request flow](../README.md#xaiagent4)

| Folder | Purpose |
| --- | --- |
| [agent/](agent) | Agent startup, FastAPI endpoints, pipeline execution, explanations, and aggregate statistics |
| [pipeline/](pipeline) | CXR-LLaVA v2 report generation and four finding-level attribution methods |
| [frontend/](frontend) | Streamlit interface and dependencies |
| [workspace/auto_requirements.txt](workspace/auto_requirements.txt) | Dependency list used during agent setup |

## Run locally

From this directory, copy [.env.example](.env.example) to `.env` and fill in your own Azure OpenAI endpoint, key, and deployment name for the Azure-backed explanation and chat features. The Compose service receives these values at runtime. It currently selects NVIDIA GPU index 2 in [docker-compose.yml](docker-compose.yml). Set the GPU entries to match your host before starting the pipeline.

```sh
docker compose up --build
```

The API is available at `http://localhost:8081` and the interface at `http://localhost:8502`. The API exposes `/health` and `/docs`. The launch scripts `cxr4xai-agent` and `cxr5xai-agent` both start the same agent bootstrapper.

The source copy keeps its existing virtual environment and runtime logs. This checkout includes the dependency list to recreate the environment and expects local runtime files under `workspace/`.
