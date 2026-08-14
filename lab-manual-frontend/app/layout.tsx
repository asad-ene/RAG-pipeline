import "./globals.css";

export const metadata = {
  title: "Lab Manual Assistant",
  description: "Ask questions about the automotive lab manual",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
