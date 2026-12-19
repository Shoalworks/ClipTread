// Base URL of the FastAPI backend. Override in .env.local for other setups.
export const API_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";
