export type Citation = {
  source_doc: string;
  title: string;
  url: string;
  effective_date: string;
  program: string;
  heading_path: string;
  chunk_text: string;
};

export type ConfidenceTier = "strong" | "check_sources" | "verified" | "not_covered";

export type Confidence = {
  tier: ConfidenceTier;
  label: string;
  reasons: string[];
};

export type FeedbackReason = "wrong_program" | "missing_detail" | "not_what_i_asked" | "other";

export type Feedback = { value: 1 | -1; reason?: FeedbackReason };

export type ApiHistory = { role: "human" | "ai"; content: string };

export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: Citation[];
  confidence?: Confidence;
  grounded?: boolean;
  traceId?: string;
  feedback?: Feedback;
  error?: boolean;
};

export type Conversation = {
  id: string;
  title: string;
  createdAt: number;
  updatedAt: number;
  messages: Message[];
};
