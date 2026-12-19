"use client";

import { useEffect, useRef } from "react";
import { loadYouTubeApi, youTubeErrorText } from "@/lib/youtube";
import type { PlayerHandle } from "./player";
import styles from "./tagger.module.css";

interface YouTubePlayerProps {
  videoId: string;
  onReady: (player: PlayerHandle | null) => void;
  onTime: (seconds: number) => void;
  onError: (message: string) => void;
}

/** A YouTube video in the IFrame Player API, exposed through the same PlayerHandle. */
export function YouTubePlayer({ videoId, onReady, onTime, onError }: YouTubePlayerProps) {
  const hostRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    let poll: number | undefined;
    let destroy: (() => void) | undefined;

    loadYouTubeApi()
      .then((YT) => {
        if (cancelled || !hostRef.current) return;
        // The API replaces the element it is given, so give it a fresh child.
        const target = document.createElement("div");
        hostRef.current.replaceChildren(target);
        const player = new YT.Player(target, {
          videoId,
          width: "100%",
          height: "100%",
          // disablekb: our shortcuts own the keyboard. rel: related videos from same channel only.
          playerVars: { disablekb: 1, rel: 0, playsinline: 1 },
          events: {
            onReady: () => {
              if (cancelled) return;
              onReady({
                currentTime: () => player.getCurrentTime(),
                duration: () => player.getDuration() || NaN,
                paused: () => player.getPlayerState() !== YT.PlayerState.PLAYING,
                seek: (s) => player.seekTo(s, true),
                play: () => player.playVideo(),
                pause: () => player.pauseVideo(),
              });
              // YouTube has no timeupdate event, so poll the playhead.
              poll = window.setInterval(() => onTime(player.getCurrentTime()), 250);
            },
            onError: (e) => onError(youTubeErrorText(e.data)),
          },
        });
        destroy = () => player.destroy();
      })
      .catch((err: Error) => {
        if (!cancelled) onError(err.message);
      });

    return () => {
      cancelled = true;
      window.clearInterval(poll);
      destroy?.();
      onReady(null);
    };
  }, [videoId, onReady, onTime, onError]);

  return <div ref={hostRef} className={styles.youtube} />;
}
