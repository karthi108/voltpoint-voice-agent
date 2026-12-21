from voltpoint_voice_agent.config import Settings
from agent import create_server

server, _agents = create_server(Settings.from_env())