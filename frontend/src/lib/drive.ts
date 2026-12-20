// Google Drive video links: parse the file id and stream the file through the backend.
import { API_URL } from "./api";

const FILE_ID = /^[A-Za-z0-9_-]{20,}$/;

/** Pull the file id out of a Google Drive share link. Null if it isn't one. */
export function parseDriveId(input: string): string | null {
  let url: URL;
  try {
    const text = input.trim();
    url = new URL(text.includes("://") ? text : `https://${text}`);
  } catch {
    return null;
  }
  const host = url.hostname;
  if (host !== "drive.google.com" && host !== "drive.usercontent.google.com" && host !== "docs.google.com") {
    return null;
  }
  // https://drive.google.com/file/d/<id>/view?usp=sharing (also /preview, /edit)
  const match = url.pathname.match(/\/file\/(?:u\/\d+\/)?d\/([^/]+)/);
  // https://drive.google.com/open?id=<id>, /uc?id=<id>, drive.usercontent.google.com/download?id=<id>
  const id = match?.[1] ?? url.searchParams.get("id");
  return id && FILE_ID.test(id) ? id : null;
}

/**
 * URL of the backend endpoint that streams the file into a <video> element. The browser can't
 * play Drive files directly (Drive refuses cross-site requests), so the backend fetches them.
 * The file must be shared as "Anyone with the link".
 */
export function driveStreamUrl(fileId: string): string {
  return `${API_URL}/drive/${encodeURIComponent(fileId)}/video`;
}

/**
 * Start the same request the player makes (Range bytes=0-) and read only the status, since
 * Drive can serve a tiny range of a quota-blocked file yet refuse the full one. Returns null if
 * Drive will serve it, or a message saying why not (quota exceeded, not shared, backend down),
 * so the page can show it instead of a player that spins forever.
 */
export async function checkDriveVideo(fileId: string): Promise<string | null> {
  let res: Response;
  try {
    res = await fetch(driveStreamUrl(fileId), { headers: { Range: "bytes=0-" } });
  } catch {
    return `Backend not reachable at ${API_URL}. Start it to play Google Drive videos.`;
  }
  if (res.ok) {
    await res.body?.cancel();
    return null;
  }
  try {
    const body = (await res.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
  } catch {
    // Not JSON; fall through to the generic message.
  }
  return `Could not load this Google Drive video (HTTP ${res.status}).`;
}
