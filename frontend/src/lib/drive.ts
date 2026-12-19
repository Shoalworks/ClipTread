// Google Drive video links: parse the file id and build a URL a <video> element can stream.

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
 * A URL that streams the file's bytes into a <video> element. The file must be shared as
 * "Anyone with the link".
 *
 * With NEXT_PUBLIC_GOOGLE_API_KEY set this uses the Drive API, which supports seeking reliably.
 * Without it, it falls back to Drive's direct download link, which works for many files but
 * Google can block (e.g. too many views of one file in a day).
 */
export function driveStreamUrl(fileId: string): string {
  const id = encodeURIComponent(fileId);
  const apiKey = process.env.NEXT_PUBLIC_GOOGLE_API_KEY;
  if (apiKey) {
    return `https://www.googleapis.com/drive/v3/files/${id}?alt=media&key=${encodeURIComponent(apiKey)}`;
  }
  return `https://drive.usercontent.google.com/download?id=${id}&export=download&confirm=t`;
}
