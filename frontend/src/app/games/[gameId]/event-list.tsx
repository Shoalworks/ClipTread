import type { GameEvent } from "@/lib/events";
import { EVENT_LABELS, formatCap, formatTime } from "./format";
import styles from "./tagger.module.css";

interface EventListProps {
  events: GameEvent[];
  activeId: string | null;
  onSeek: (event: GameEvent) => void;
  onDelete: (event: GameEvent) => void;
}

export function EventList({ events, activeId, onSeek, onDelete }: EventListProps) {
  if (events.length === 0) {
    return <p className={styles.muted}>No events yet. Play the video and press a key to tag.</p>;
  }
  return (
    <table className={styles.events}>
      <thead>
        <tr>
          <th>Time</th>
          <th>Event</th>
          <th>Team</th>
          <th>Cap</th>
          <th>
            <span className={styles.visuallyHidden}>Actions</span>
          </th>
        </tr>
      </thead>
      <tbody>
        {events.map((event) => (
          <tr
            key={event.id}
            className={event.id === activeId ? styles.activeRow : undefined}
            onClick={() => onSeek(event)}
            title="Jump to 2 s before this event"
          >
            <td>
              {/* Click bubbles to the row; the button makes rows reachable by keyboard. */}
              <button type="button" className={styles.seekButton}>
                {formatTime(event.time_s)}
              </button>
            </td>
            <td>{EVENT_LABELS[event.type]}</td>
            <td>
              <span className={event.team === "home" ? styles.home : styles.away}>
                {event.team}
              </span>
            </td>
            <td>{formatCap(event.cap_number)}</td>
            <td>
              <button
                type="button"
                className={styles.deleteButton}
                aria-label={`Delete ${EVENT_LABELS[event.type]} at ${formatTime(event.time_s)}`}
                onClick={(e) => {
                  e.stopPropagation();
                  onDelete(event);
                }}
              >
                Delete
              </button>
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
