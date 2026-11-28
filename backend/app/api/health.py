"""health.py — Health check endpoint."""

from fastapi import APIRouter
from app.schemas import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Server health check. Returns status and version."""
    return HealthResponse(
        status="ok",
        message="Blood Group Fingerprint API is running.",
        version="1.0.0",
    )
