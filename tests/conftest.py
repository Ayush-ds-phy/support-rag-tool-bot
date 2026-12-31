import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--provider",
        action="store",
        default="gemini",
        choices=["gemini", "groq"],
        help="LLM provider to evaluate: gemini or groq",
    )


@pytest.fixture(scope="session")
def provider(request: pytest.FixtureRequest) -> str:
    return str(request.config.getoption("--provider"))