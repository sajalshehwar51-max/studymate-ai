import "dotenv/config";
import express, { type Request, type Response } from "express";
import path from "path";
import fs from "fs";
import { fileURLToPath } from "url";
import { GoogleGenAI, ThinkingLevel, Type } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const GEMINI_MODEL = "gemini-4-hydrogen";

type DifficultyLevel = "Beginner" | "Intermediate" | "Advanced";

const VALID_DIFFICULTIES: readonly DifficultyLevel[] = [
  "Beginner",
  "Intermediate",
  "Advanced",
];

function normalizeDifficulty(value: unknown): DifficultyLevel {
  if (typeof value === "string" && VALID_DIFFICULTIES.includes(value as DifficultyLevel)) {
    return value as DifficultyLevel;
  }
  return "Intermediate";
}

function getDifficultyGuidance(difficulty: DifficultyLevel): string {
  switch (difficulty) {
    case "Beginner":
      return (
        "Audience: First-year university student or newcomer to the subject. " +
        "Use simple, clear, everyday English, avoid unexplained jargon, introduce foundational terminology gently, and use relatable analogies."
      );
    case "Intermediate":
      return (
        "Audience: Undergraduate university student taking core coursework. " +
        "Balance accessible English with accurate academic terminology, explain mechanisms step by step, and use concrete university-level examples."
      );
    case "Advanced":
      return (
        "Audience: Upper-division undergraduate or graduate student preparing for exams or research. " +
        "Provide deep conceptual precision, formal relationships, subtle edge cases, and rigorous examples while keeping the prose structured and clear."
      );
  }
}

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    throw new HttpError(
      500,
      "Gemini API key is missing. Add GEMINI_API_KEY in Settings > Secrets to enable AI study tools."
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

class HttpError extends Error {
  statusCode: number;

  constructor(statusCode: number, message: string) {
    super(message);
    this.statusCode = statusCode;
  }
}

function extractReadableErrorMessage(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed.startsWith("{")) {
    try {
      const parsed = JSON.parse(trimmed) as {
        error?: { message?: string };
        message?: string;
      };
      const nested = parsed?.error?.message || parsed?.message;
      if (typeof nested === "string" && nested.trim()) {
        return nested.trim();
      }
    } catch {
      // Fall through to raw message
    }
  }
  return trimmed;
}

function parseGeminiError(err: unknown): { status: number; message: string } {
  if (err instanceof HttpError) {
    return { status: err.statusCode, message: err.message };
  }

  const rawMessage = err instanceof Error ? err.message : String(err);
  const readable = extractReadableErrorMessage(rawMessage);
  const lower = rawMessage.toLowerCase();

  if (lower.includes("api_key_invalid") || lower.includes("api key not valid")) {
    return {
      status: 400,
      message: "The configured Gemini API key is invalid. Please check GEMINI_API_KEY in Settings > Secrets.",
    };
  }
  if (lower.includes("permission_denied") || lower.includes("403")) {
    return {
      status: 403,
      message: "Gemini API access was denied. Please verify your API key permissions in Settings > Secrets.",
    };
  }
  if (lower.includes("resource_exhausted") || lower.includes("429") || lower.includes("quota")) {
    return {
      status: 429,
      message: "Gemini API rate limit reached. Please wait a moment and try again.",
    };
  }
  if (lower.includes("503") || lower.includes("unavailable") || lower.includes("high demand")) {
    return {
      status: 503,
      message: "Gemini AI is experiencing temporary high demand. Please wait a few seconds and click Try Again.",
    };
  }
  if (lower.includes("not_found") || lower.includes("404")) {
    return {
      status: 502,
      message: "The requested Gemini model was unavailable. Please try again shortly.",
    };
  }

  return {
    status: 500,
    message: readable || "An unexpected error occurred while contacting Gemini AI.",
  };
}

async function withRetry<T>(fn: () => Promise<T>, maxRetries = 2): Promise<T> {
  let lastError: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastError = err;
      const msg = (err instanceof Error ? err.message : String(err)).toLowerCase();
      const isTransient =
        msg.includes("503") ||
        msg.includes("500") ||
        msg.includes("unavailable") ||
        msg.includes("high demand") ||
        msg.includes("timeout") ||
        msg.includes("econnreset");
      if (!isTransient || attempt === maxRetries) {
        throw err;
      }
      const delayMs = 600 * Math.pow(2, attempt);
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }
  throw lastError;
}

const app = express();
app.use(express.json({ limit: "1mb" }));

app.get("/api/health", (_req: Request, res: Response) => {
  const hasKey = Boolean(
    process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY.trim() !== "MY_GEMINI_API_KEY"
  );
  res.json({ ok: true, configured: hasKey });
});

// 1. AI Topic Explainer
app.post("/api/explain", async (req: Request, res: Response) => {
  try {
    const topic = typeof req.body?.topic === "string" ? req.body.topic.trim() : "";
    const context = typeof req.body?.context === "string" ? req.body.context.trim() : "";
    const difficulty = normalizeDifficulty(req.body?.difficulty);

    if (!topic) {
      return res.status(400).json({ error: "Please enter a topic you want explained." });
    }
    if (topic.length > 300) {
      return res.status(400).json({ error: "Topic must be 300 characters or fewer." });
    }

    const ai = getGeminiClient();
    const guidance = getDifficultyGuidance(difficulty);

    const prompt = [
      `Explain the university study topic: "${topic}".`,
      context ? `Additional course context from student: "${context}".` : "",
      `Difficulty Level: ${difficulty}.`,
      "Write in clear, simple English with concrete examples so the student truly understands the concept.",
    ]
      .filter(Boolean)
      .join("\n");

    const response = await withRetry(() =>
      ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: prompt,
        config: {
          thinkingConfig: {
            thinkingLevel: difficulty === "Advanced" ? ThinkingLevel.MEDIUM : ThinkingLevel.LOW,
          },
          systemInstruction:
            `You are StudyMate AI, an encouraging and crystal-clear university tutor. ${guidance} ` +
            "Return well-structured JSON matching the requested schema. Keep explanations clear, accurate, and easy to read.",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              title: { type: Type.STRING, description: "Clean academic title for the topic." },
              oneLineSummary: {
                type: Type.STRING,
                description: "A single crisp sentence summarizing the core idea.",
              },
              simpleExplanation: {
                type: Type.STRING,
                description:
                  "A clear 2-3 paragraph explanation in simple, plain English tailored to the difficulty level. Separate paragraphs with double newlines.",
              },
              keyConcepts: {
                type: Type.ARRAY,
                description: "3 to 4 essential building-block concepts.",
                items: {
                  type: Type.OBJECT,
                  properties: {
                    term: { type: Type.STRING },
                    explanation: { type: Type.STRING },
                  },
                  required: ["term", "explanation"],
                },
              },
              examples: {
                type: Type.ARRAY,
                description: "2 to 3 concrete, relatable real-world or coursework examples.",
                items: {
                  type: Type.OBJECT,
                  properties: {
                    title: { type: Type.STRING },
                    scenario: { type: Type.STRING },
                    takeaway: { type: Type.STRING },
                  },
                  required: ["title", "scenario", "takeaway"],
                },
              },
              commonMisconception: {
                type: Type.OBJECT,
                description: "One frequent mistake students make and the accurate correction.",
                properties: {
                  myth: { type: Type.STRING },
                  reality: { type: Type.STRING },
                },
                required: ["myth", "reality"],
              },
              studyTip: {
                type: Type.STRING,
                description: "One actionable tip to remember or practice this topic for exams.",
              },
            },
            required: [
              "title",
              "oneLineSummary",
              "simpleExplanation",
              "keyConcepts",
              "examples",
              "commonMisconception",
              "studyTip",
            ],
          },
        },
      })
    );

    const rawText = (response.text ?? "").trim();
    if (!rawText) {
      throw new HttpError(502, "Gemini returned an empty response. Please try again.");
    }

    const parsed = JSON.parse(rawText);
    return res.json({ data: parsed, difficulty });
  } catch (err) {
    const { status, message } = parseGeminiError(err);
    return res.status(status).json({ error: message });
  }
});

// 2. Smart Notes Generator
app.post("/api/notes", async (req: Request, res: Response) => {
  try {
    const topic = typeof req.body?.topic === "string" ? req.body.topic.trim() : "";
    const focusArea = typeof req.body?.focusArea === "string" ? req.body.focusArea.trim() : "";
    const difficulty = normalizeDifficulty(req.body?.difficulty);

    if (!topic) {
      return res.status(400).json({ error: "Please enter a subject or topic to generate notes." });
    }
    if (topic.length > 300) {
      return res.status(400).json({ error: "Topic must be 300 characters or fewer." });
    }

    const ai = getGeminiClient();
    const guidance = getDifficultyGuidance(difficulty);

    const prompt = [
      `Create organized university study notes for: "${topic}".`,
      focusArea ? `Particular focus or syllabus scope: "${focusArea}".` : "",
      `Difficulty Level: ${difficulty}.`,
      "Include clear headings, key definitions, structured bullet points, high-yield exam takeaways, and a quick active-recall question.",
    ]
      .filter(Boolean)
      .join("\n");

    const response = await withRetry(() =>
      ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: prompt,
        config: {
          thinkingConfig: {
            thinkingLevel: difficulty === "Advanced" ? ThinkingLevel.MEDIUM : ThinkingLevel.LOW,
          },
          systemInstruction:
            `You are StudyMate AI, an expert academic note-taker for university students. ${guidance} ` +
            "Produce concise, scannable, well-organized study notes strictly following the JSON schema.",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              title: { type: Type.STRING, description: "Organized lecture note title." },
              subjectArea: { type: Type.STRING, description: "Academic discipline, e.g., Organic Chemistry." },
              overview: { type: Type.STRING, description: "Brief 2-sentence overview of the topic." },
              definitions: {
                type: Type.ARRAY,
                description: "4 to 6 key definitions students must know.",
                items: {
                  type: Type.OBJECT,
                  properties: {
                    term: { type: Type.STRING },
                    definition: { type: Type.STRING },
                  },
                  required: ["term", "definition"],
                },
              },
              sections: {
                type: Type.ARRAY,
                description: "3 to 4 structured topic sections with headings and bullet points.",
                items: {
                  type: Type.OBJECT,
                  properties: {
                    heading: { type: Type.STRING },
                    summary: { type: Type.STRING },
                    bulletPoints: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                    },
                  },
                  required: ["heading", "summary", "bulletPoints"],
                },
              },
              importantPoints: {
                type: Type.ARRAY,
                description: "4 to 5 high-yield exam points to remember.",
                items: { type: Type.STRING },
              },
              quickReviewPrompt: {
                type: Type.STRING,
                description: "One self-test question for active recall after reading the notes.",
              },
            },
            required: [
              "title",
              "subjectArea",
              "overview",
              "definitions",
              "sections",
              "importantPoints",
              "quickReviewPrompt",
            ],
          },
        },
      })
    );

    const rawText = (response.text ?? "").trim();
    if (!rawText) {
      throw new HttpError(502, "Gemini returned empty notes. Please try again.");
    }

    const parsed = JSON.parse(rawText);
    return res.json({ data: parsed, difficulty });
  } catch (err) {
    const { status, message } = parseGeminiError(err);
    return res.status(status).json({ error: message });
  }
});

// 3. MCQ Generator (5 questions, 4 options each, correct answer & explanation)
app.post("/api/mcq", async (req: Request, res: Response) => {
  try {
    const topic = typeof req.body?.topic === "string" ? req.body.topic.trim() : "";
    const difficulty = normalizeDifficulty(req.body?.difficulty);

    if (!topic) {
      return res.status(400).json({ error: "Please enter a topic to generate a 5-question quiz." });
    }
    if (topic.length > 300) {
      return res.status(400).json({ error: "Topic must be 300 characters or fewer." });
    }

    const ai = getGeminiClient();
    const guidance = getDifficultyGuidance(difficulty);

    const prompt = [
      `Generate a 5-question multiple-choice quiz on "${topic}" at the ${difficulty} level.`,
      "Requirements:",
      "- Generate EXACTLY 5 multiple-choice questions.",
      "- Each question MUST have EXACTLY 4 distinct options.",
      "- Provide correctIndex (0, 1, 2, or 3) corresponding to the exact index of the correct option in the options array.",
      "- Vary the correctIndex across questions so they are not all the same letter.",
      "- Provide a clear, educational explanation for each question.",
    ].join("\n");

    const response = await withRetry(() =>
      ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: prompt,
        config: {
          thinkingConfig: {
            thinkingLevel: difficulty === "Advanced" ? ThinkingLevel.MEDIUM : ThinkingLevel.LOW,
          },
          systemInstruction:
            `You are StudyMate AI, a university exam designer. ${guidance} ` +
            "Always output exactly 5 high-quality MCQs with 4 options each and accurate explanations.",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              quizTitle: { type: Type.STRING },
              topic: { type: Type.STRING },
              questions: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    id: { type: Type.INTEGER },
                    question: { type: Type.STRING },
                    options: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                    },
                    correctIndex: {
                      type: Type.INTEGER,
                      description: "Zero-based index (0 to 3) of the correct option.",
                    },
                    explanation: {
                      type: Type.STRING,
                      description: "Clear explanation of why the correct option is right.",
                    },
                  },
                  required: ["id", "question", "options", "correctIndex", "explanation"],
                },
              },
            },
            required: ["quizTitle", "topic", "questions"],
          },
        },
      })
    );

    const rawText = (response.text ?? "").trim();
    if (!rawText) {
      throw new HttpError(502, "Gemini returned an empty quiz. Please try again.");
    }

    const parsed = JSON.parse(rawText);
    const rawQuestions = Array.isArray(parsed?.questions) ? parsed.questions.slice(0, 5) : [];

    if (rawQuestions.length === 0) {
      throw new HttpError(502, "Quiz generation did not return any questions. Please try again.");
    }

    const sanitizedQuestions = rawQuestions.map((q: Record<string, unknown>, idx: number) => {
      const options = Array.isArray(q.options)
        ? q.options.map((opt) => String(opt)).slice(0, 4)
        : [];
      while (options.length < 4) {
        options.push(`Option ${options.length + 1}`);
      }
      const rawIdx = typeof q.correctIndex === "number" ? Math.round(q.correctIndex) : 0;
      const correctIndex = Math.max(0, Math.min(3, rawIdx));
      return {
        id: idx + 1,
        question: String(q.question ?? `Question ${idx + 1}`),
        options,
        correctIndex,
        explanation: String(q.explanation ?? "Review the core concept for this topic."),
      };
    });

    return res.json({
      data: {
        quizTitle: String(parsed.quizTitle ?? `${topic} Practice Quiz`),
        topic: String(parsed.topic ?? topic),
        questions: sanitizedQuestions,
      },
      difficulty,
    });
  } catch (err) {
    const { status, message } = parseGeminiError(err);
    return res.status(status).json({ error: message });
  }
});

// 4. AI Study Assistant (Streaming Chat via SSE)
app.post("/api/chat", async (req: Request, res: Response) => {
  try {
    const rawMessages: unknown[] = Array.isArray(req.body?.messages)
      ? (req.body.messages as unknown[])
      : [];
    const difficulty = normalizeDifficulty(req.body?.difficulty);
    const subjectContext =
      typeof req.body?.subjectContext === "string" ? req.body.subjectContext.trim() : "";

    const validMessages = rawMessages
      .filter(
        (m: unknown): m is { role: "user" | "model"; text: string } =>
          Boolean(
            m &&
              typeof m === "object" &&
              ((m as { role?: unknown }).role === "user" ||
                (m as { role?: unknown }).role === "model") &&
              typeof (m as { text?: unknown }).text === "string" &&
              (m as { text: string }).text.trim().length > 0
          )
      )
      .slice(-20);

    // Ensure conversation begins with a user turn as required by Gemini API
    const firstUserIdx = validMessages.findIndex((m) => m.role === "user");
    const conversation = firstUserIdx >= 0 ? validMessages.slice(firstUserIdx) : [];

    if (conversation.length === 0 || conversation[conversation.length - 1].role !== "user") {
      return res.status(400).json({ error: "Please enter a question for the Study Assistant." });
    }

    const ai = getGeminiClient();
    const guidance = getDifficultyGuidance(difficulty);

    const systemInstruction = [
      "You are StudyMate AI, a supportive, accurate university study assistant.",
      guidance,
      subjectContext ? `Current study focus: ${subjectContext}.` : "",
      "Format your answers cleanly using short headings, bullet points, or code/math blocks when helpful. Walk through reasoning step by step when solving academic problems.",
    ]
      .filter(Boolean)
      .join(" ");

    res.setHeader("Content-Type", "text/event-stream");
    res.setHeader("Cache-Control", "no-cache");
    res.setHeader("Connection", "keep-alive");
    res.flushHeaders?.();

    const stream = await ai.models.generateContentStream({
      model: GEMINI_MODEL,
      contents: conversation.map((m) => ({
        role: m.role,
        parts: [{ text: m.text }],
      })),
      config: {
        thinkingConfig: {
          thinkingLevel: ThinkingLevel.LOW,
        },
        systemInstruction,
      },
    });

    for await (const chunk of stream) {
      const text = chunk.text ?? "";
      if (text) {
        res.write(`data: ${JSON.stringify({ text })}\n\n`);
      }
    }

    res.write(`data: ${JSON.stringify({ done: true })}\n\n`);
    res.end();
  } catch (err) {
    const { status, message } = parseGeminiError(err);
    if (!res.headersSent) {
      return res.status(status).json({ error: message });
    }
    res.write(`data: ${JSON.stringify({ error: message })}\n\n`);
    res.end();
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, "dist");
    if (fs.existsSync(distDir)) {
      app.use(express.static(distDir));
      app.get("*", (_req: Request, res: Response) => {
        res.sendFile(path.join(distDir, "index.html"));
      });
    }
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`StudyMate AI server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
