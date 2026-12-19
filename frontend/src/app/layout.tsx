import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ClipTread",
  description: "Water polo video tagging, stats and highlight reels",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
