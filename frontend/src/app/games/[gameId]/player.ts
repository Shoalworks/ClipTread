/** What the tagger needs from a video player, whether a local file or a YouTube embed. */
export interface PlayerHandle {
  currentTime(): number;
  /** Seconds, or NaN when not known yet. */
  duration(): number;
  paused(): boolean;
  seek(seconds: number): void;
  play(): void;
  pause(): void;
}

export type VideoSource =
  | { kind: "file"; url: string; name: string }
  | { kind: "youtube"; videoId: string }
  | { kind: "drive"; fileId: string };
