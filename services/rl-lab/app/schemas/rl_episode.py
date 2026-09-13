from pydantic import BaseModel
class RlEpisode(BaseModel):
    episode_id: str
    total_reward: float
    final_balance: float
    research_only: bool = True

