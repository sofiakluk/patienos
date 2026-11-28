import { createRoot } from "react-dom/client";
import App from "./App";
import "./styles.css";

// No StrictMode: its double-run of effects in development would open two voice
// connections to the same conversation, and the first one's save on hang-up
// could race the second.
createRoot(document.getElementById("root")!).render(<App />);
