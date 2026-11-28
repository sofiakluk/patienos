import { useState } from "react";
import type { CasePreview } from "./api";
import CasePicker, { type StartChoice } from "./CasePicker";
import Session from "./Session";

type Screen =
  | { name: "picker" }
  | { name: "session"; conversationId: string; preview: CasePreview; voice: boolean };

export default function App() {
  const [screen, setScreen] = useState<Screen>({ name: "picker" });

  if (screen.name === "session") {
    return (
      <Session
        key={screen.conversationId}
        conversationId={screen.conversationId}
        preview={screen.preview}
        voice={screen.voice}
        onLeave={() => setScreen({ name: "picker" })}
      />
    );
  }
  return (
    <CasePicker
      onStart={({ conversationId, preview, voice }: StartChoice) =>
        setScreen({ name: "session", conversationId, preview, voice })
      }
    />
  );
}
