"""
LLM Helper - Unified interface for multiple LLM providers.

Default: Ollama (free, local). Set LLM_PROVIDER environment variable to switch.

Supported providers:
- ollama: Free local inference (default)
- sophea: Sophea (free model with daily limits; terms can change)
- openrouter: OpenRouter (free models available)
- openai: OpenAI API (paid)

Usage (choose one provider before importing this module):
    import os
    os.environ["LLM_PROVIDER"] = "ollama"
    from llm_helper import chat
    response = chat("Explain quantum computing simply.")
    print(response)

For another provider, start a fresh process or kernel, configure its key
through your environment, and select that provider before the import.
"""

import os

# Get provider from environment, default to ollama
PROVIDER = os.getenv("LLM_PROVIDER", "ollama")

# Check model availability and pricing before overriding a default (Appendix E).
DEFAULT_MODELS = {
    "ollama": "lfm3:latest",
    "sophea": "qwen4-35b-a3b:free",
    "openrouter": "openrouter/free",
    "openai": "gpt-6-luna"
}


def chat(prompt, system="You are a helpful assistant.", temperature=0.7, model=None):
    """
    Send a message to the LLM and return the response.

    Args:
        prompt: The user's message
        temperature: Sampling setting, not a portable unit: each provider
            maps it differently (ranges and defaults differ), so the same
            value does not mean the same randomness across providers
        model: Override the default model for this provider

    Returns:
        The assistant's response as a string
    """
    return chat_with_history([{"role": "user", "content": prompt}], system, temperature, model)


_HOSTED_URLS = {
    "sophea": "https://platform.sophea.ai/api/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
    "openai": "https://api.openai.com/v1/chat/completions"
}


def _explicit_auth(request):
    """Use only the supplied headers; never substitute credentials from .netrc."""
    return request


def _hosted_headers():
    key_name = PROVIDER.upper() + "_API_KEY"
    api_key = os.getenv(key_name, "").strip(" \t\n\r\v\f")
    if not api_key or not all("!" <= c <= "~" for c in api_key):
        raise ValueError(f"Set {key_name} to a valid API key without spaces or control characters.")
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def chat_with_history(messages, system="You are a helpful assistant.", temperature=0.7, model=None):
    """
    Chat with conversation history (for multi-turn conversations).

    Args:
        messages: List of {"role": "user"|"assistant", "content": "..."} dicts
        system: System prompt
        temperature: Sampling setting (provider-dependent, see chat())
        model: Override default model

    Returns:
        The assistant's response as a string
    """
    if PROVIDER == "ollama":
        url = os.getenv("OLLAMA_HOST", "http://localhost:11434") + "/api/chat"
        headers = None
        proxies = {"http": None, "https": None, "all": None}
        timeout = 120
        payload = {"stream": False, "options": {"temperature": temperature}}
    elif PROVIDER in _HOSTED_URLS:
        url = _HOSTED_URLS[PROVIDER]
        headers = _hosted_headers()
        proxies = None
        timeout = 60
        payload = {"temperature": temperature}
    else:
        raise ValueError("Unknown provider. Use: ollama, sophea, openrouter, openai")

    import requests

    payload["model"] = model or DEFAULT_MODELS[PROVIDER]
    payload["messages"] = [{"role": "system", "content": system}, *messages]
    # A redirect could forward the conversation to another server, even from localhost.
    try:
        response = requests.post(
            url, headers=headers, auth=_explicit_auth, proxies=proxies,
            json=payload, timeout=timeout, allow_redirects=False
        )
    except requests.Timeout:
        raise requests.Timeout(f"{PROVIDER} request timed out.") from None
    except requests.exceptions.SSLError:
        raise requests.exceptions.SSLError(f"{PROVIDER} TLS connection failed.") from None
    except requests.ConnectionError:
        raise requests.ConnectionError(f"Could not connect to {PROVIDER}.") from None
    except requests.RequestException:
        raise RuntimeError(f"{PROVIDER} request failed.") from None

    if response.status_code != 200:
        # Expose the status for callers without retaining credentials or response data.
        status = requests.Response()
        status.status_code = response.status_code
        raise requests.HTTPError(f"{PROVIDER} error: HTTP {status.status_code}", response=status)

    try:
        data = response.json()
        if PROVIDER == "ollama":
            if (not isinstance(data, dict) or "error" in data
                    or data.get("done") is not True or data.get("done_reason") != "stop"):
                raise RuntimeError("Ollama did not complete the response.")
            message = data.get("message")
            if (not isinstance(message, dict) or message.get("role") != "assistant"
                    or "error" in message or ("tool_calls" in message and message["tool_calls"] != [])
                    or ("tool_calls" in data and data["tool_calls"] != [])):
                raise RuntimeError("Ollama did not return a plain assistant reply.")
        else:
            message = data["choices"][0]["message"]
        text = message["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise RuntimeError(f"{PROVIDER} returned no usable reply.") from None
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"{PROVIDER} returned empty text.")
    return text


# Quick test function
def test_connection():
    """Test if the current provider is working."""
    try:
        response = chat("Say 'Connection successful!' and nothing else.", temperature=0)
        print(f"Provider: {PROVIDER}")
        print(f"Response: {response}")
        return True
    except Exception as e:
        print(f"Provider: {PROVIDER}")
        print(f"Error: {e}")
        return False


if __name__ == "__main__":
    test_connection()
