from pydantic import BaseModel
class RlPolicy(BaseModel):
    policy_version: str
    algorithm: str
    status: str = "trained"
    auto_deploy_allowed: bool = False

