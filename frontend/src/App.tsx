import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
  API,
  AUTH_SESSION_EXPIRED_EVENT,
  clearAccessToken,
  hasAccessToken,
  login,
  request,
  requestImage,
  setAccessToken,
} from "./api";
import type { Attempt, Question } from "./api";

type Page = "dashboard" | "instructions" | "exam" | "result" | "solutions" | "analysis" | "review";
type GenerationJob = {
  id: string;
  status: "queued" | "running" | "completed" | "failed";
  progress_current: number;
  progress_total: number;
  attempt_id: string | null;
  failure_reason: string | null;
};
type ReviewDocument = {
  id: number;
  path: string;
  year: number | null;
  status: string;
  pages: number;
};
type ReviewQuestion = {
  id: string;
  session: number | null;
  number: number | null;
  exam_section: "GA" | "CS";
  stem: string;
  source_page: number | null;
  manually_transcribed: boolean;
  has_indexable_stem: boolean;
};
type ReviewData = {
  questions: Record<string, unknown>[];
  documents: ReviewDocument[];
};
type ReviewDetail = {
  document: ReviewDocument & { completed_at: string | null };
  reviewed_pages: number[];
  expected_questions: { session: number; exam_section: "GA" | "CS"; number: number }[];
  questions: ReviewQuestion[];
};
type ExpectedRange = {
  session: number;
  exam_section: "GA" | "CS";
  first: number;
  last: number;
};
type Analysis = {
  profile: {
    profile_id?: string;
    topic_weightage: Record<string, number>;
    source_question_count: number;
    excluded_out_of_syllabus_count: number;
    limitations: string[];
    type_and_marks_by_topic: Record<string, Record<string, number>>;
    difficulty_by_topic: Record<string, Record<string, number>>;
    skill_by_topic: Record<string, Record<string, number>>;
    recurring_concept_combinations: [string, number][];
    distractor_styles: [string, number][];
    nat_answer_formats: Record<string, number>;
  };
  subjects: string[];
  syllabus_topics: { subject: string; topic: string }[];
  documents: { total: number; needs_ocr_or_review: number };
  questions: { total: number; review_required: number; out_of_syllabus: number };
  generation: { accepted: number; rejected: number; duplicates_caught: number; estimated_api_cost_usd: number };
};
type Result = {
  score: number;
  maximum_score: number;
  accuracy: number;
  attempted: number;
  question_count: number;
  topic_breakdown: Record<string, { score: number; possible: number; attempted: number }>;
  subject_breakdown: Record<string, { score: number; possible: number }>;
  weak_areas: [string, { score: number; possible: number; attempted: number }][];
};

function AuthenticatedImage({
  path,
  alt,
  className,
  loading = "lazy",
}: {
  path: string;
  alt: string;
  className?: string;
  loading?: "lazy" | "eager";
}) {
  const container = useRef<HTMLDivElement>(null);
  const [source, setSource] = useState("");
  const [imageError, setImageError] = useState("");

  useEffect(() => {
    let cancelled = false;
    let objectUrl = "";
    let observer: IntersectionObserver | undefined;
    const load = () => {
      void requestImage(path).then((url) => {
        if (cancelled) URL.revokeObjectURL(url);
        else {
          objectUrl = url;
          setSource(url);
        }
      }).catch((err) => setImageError((err as Error).message));
    };
    setSource("");
    setImageError("");
    if (loading === "lazy" && container.current && "IntersectionObserver" in window) {
      observer = new IntersectionObserver((entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          observer?.disconnect();
          load();
        }
      });
      observer.observe(container.current);
    } else {
      load();
    }
    return () => {
      cancelled = true;
      observer?.disconnect();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [loading, path]);

  return (
    <div ref={container}>
      {source
        ? <img className={className} src={source} alt={alt} />
        : <p role={imageError ? "alert" : "status"}>{imageError || "Loading source image…"}</p>}
    </div>
  );
}

function App() {
  const [authenticated, setAuthenticated] = useState(hasAccessToken);
  const [password, setPassword] = useState("");
  const [signInError, setSignInError] = useState("");
  const [signingIn, setSigningIn] = useState(false);
  const [page, setPage] = useState<Page>("dashboard");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [attempt, setAttempt] = useState<Attempt | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [generationProgress, setGenerationProgress] = useState({ current: 0, total: 0 });
  const [selected, setSelected] = useState(0);
  const [activeSection, setActiveSection] = useState<"GA" | "CS">("GA");
  const [seconds, setSeconds] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [calculatorOpen, setCalculatorOpen] = useState(false);
  const [calculatorValue, setCalculatorValue] = useState("");
  const [reportText, setReportText] = useState("");
  const [reportQuestionId, setReportQuestionId] = useState("");
  const [adaptive, setAdaptive] = useState(false);
  const [weakTopics, setWeakTopics] = useState<string[]>([]);
  const [selectedSubject, setSelectedSubject] = useState("");
  const [selectedTopic, setSelectedTopic] = useState("");
  const [loadingCorpus, setLoadingCorpus] = useState(false);
  const [reviewData, setReviewData] = useState<ReviewData | null>(null);
  const saveQueue = useRef<Promise<void>>(Promise.resolve());
  const submitting = useRef(false);

  useEffect(() => {
    function handleSessionExpired() {
      setAuthenticated(false);
      setPassword("");
      setSignInError("Your session has expired. Please sign in again.");
    }
    window.addEventListener(AUTH_SESSION_EXPIRED_EVENT, handleSessionExpired);
    return () => window.removeEventListener(AUTH_SESSION_EXPIRED_EVENT, handleSessionExpired);
  }, []);

  async function handleSignIn(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSigningIn(true);
    setSignInError("");
    try {
      const result = await login(password);
      setAccessToken(result.access_token);
      setPassword("");
      setAuthenticated(true);
    } catch (err) {
      setSignInError((err as Error).message);
    } finally {
      setSigningIn(false);
    }
  }

  function handleSignOut() {
    clearAccessToken();
    setPassword("");
    setSignInError("");
    setAuthenticated(false);
  }

  const loadAnalysis = useCallback(async () => {
    try {
      const data = await request<Analysis>("/analysis");
      setAnalysis(data);
      const preference = await request<{ enabled: boolean; weak_topics: string[] }>("/preferences/adaptive");
      setAdaptive(preference.enabled);
      setWeakTopics(preference.weak_topics);
    } catch (err) {
      setError((err as Error).message);
    }
  }, []);

  useEffect(() => {
    if (!authenticated) return;
    void loadAnalysis();
    const savedJobId = localStorage.getItem("activeGeneration");
    if (savedJobId) {
      setBusy(true);
      void waitForGeneration(savedJobId)
        .catch((err) => setError((err as Error).message))
        .finally(() => setBusy(false));
    }
    const savedId = localStorage.getItem("activeAttempt");
    if (savedId) {
      request<Attempt>(`/attempts/${savedId}`).then((saved) => {
        if (saved.status === "in_progress") {
          setAttempt(saved);
          setSeconds(saved.remaining_seconds);
          setSelected(0);
          setPage("exam");
        } else {
          localStorage.removeItem("activeAttempt");
          setAttempt(saved);
          request<Result>(`/attempts/${savedId}/results`).then((savedResult) => {
            setResult(savedResult);
            setPage("result");
          }).catch((err) => setError(err.message));
        }
      }).catch(() => localStorage.removeItem("activeAttempt"));
    } else {
      const lastId = localStorage.getItem("lastAttempt");
      if (lastId) {
        request<Attempt>(`/attempts/${lastId}`).then((saved) => {
          if (saved.status === "submitted") {
            setAttempt(saved);
            return request<Result>(`/attempts/${lastId}/results`);
          }
          return null;
        }).then((savedResult) => {
          if (savedResult) {
            setResult(savedResult);
            setPage("result");
          }
        }).catch((err) => setError(err.message));
      }
    }
  }, [authenticated, loadAnalysis]);

  useEffect(() => {
    if (page !== "exam" || !attempt || attempt.status !== "in_progress") return;
    const timer = window.setInterval(() => {
      setSeconds((current) => Math.max(0, current - 1));
      setElapsed((current) => current + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [page, attempt?.id, attempt?.status]);

  useEffect(() => {
    if (page === "exam" && seconds === 0 && attempt?.status === "in_progress" && !submitting.current) {
      void submitExam();
    }
  }, [seconds, page, attempt?.id, attempt?.status]);


  const currentQuestion = attempt?.questions[selected];
  const sectionQuestions = useMemo(
    () => attempt?.questions.filter((question) => (question.subject === "General Aptitude" ? "GA" : "CS") === activeSection) || [],
    [attempt, activeSection],
  );
  const topics = analysis?.syllabus_topics || [];
  const subjects = analysis?.subjects || [];

  useEffect(() => {
    if (page === "exam" && elapsed > 0 && elapsed % 15 === 0 && currentQuestion) {
      void saveQuestion(currentQuestion, {}, 15);
      setElapsed(0);
    }
  }, [elapsed, page, currentQuestion?.id]);

  async function begin(mode: "full" | "subject" | "topic", filter?: string) {
    setBusy(true);
    setError("");
    try {
      const body: Record<string, unknown> = { mode };
      if (mode === "subject") body.subject = filter;
      if (mode === "topic") body.topic = filter;
      if (adaptive) body.adaptive_topics = weakTopics;
      const created = await request<Pick<GenerationJob, "id" | "progress_current" | "progress_total">>("/attempts", {
        method: "POST",
        body: JSON.stringify(body),
      });
      localStorage.setItem("activeGeneration", created.id);
      setGenerationProgress({ current: created.progress_current, total: created.progress_total });
      await waitForGeneration(created.id);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function waitForGeneration(jobId: string) {
    while (true) {
      const job = await request<GenerationJob>(`/generation-jobs/${jobId}`);
      setGenerationProgress({ current: job.progress_current, total: job.progress_total });
      if (job.status === "failed") {
        localStorage.removeItem("activeGeneration");
        throw new Error(job.failure_reason || "Mock generation failed.");
      }
      if (job.status === "completed") {
        if (!job.attempt_id) throw new Error("Generation completed without an exam attempt.");
        const loaded = await request<Attempt>(`/attempts/${job.attempt_id}`);
        localStorage.removeItem("activeGeneration");
        localStorage.setItem("activeAttempt", loaded.id);
        setAttempt(loaded);
        setSelected(0);
        setActiveSection("GA");
        setSeconds(loaded.remaining_seconds);
        setPage("exam");
        return;
      }
      await new Promise((resolve) => window.setTimeout(resolve, 2000));
    }
  }

  async function resumeGeneration() {
    const jobId = localStorage.getItem("activeGeneration");
    if (!jobId) return;
    setBusy(true);
    setError("");
    try {
      await waitForGeneration(jobId);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function loadCorpus() {
    setLoadingCorpus(true);
    setError("");
    try {
      await request("/ingest", { method: "POST", body: "{}" });
      const refreshed = await request<Analysis>("/analysis");
      setAnalysis(refreshed);
      if (refreshed.subjects.length === 0) {
        throw new Error("Ingestion completed, but no syllabus subjects were found. Check the syllabus PDF and Review queue.");
      }
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoadingCorpus(false);
    }
  }

  async function saveQuestion(question: Question, values: Partial<Question> = {}, spent = 0) {
    if (!attempt) return;
    const updated = { ...question, ...values };
    const answered = updated.response !== null && updated.response !== "" && !(Array.isArray(updated.response) && updated.response.length === 0);
    updated.state = updated.marked_for_review
      ? (answered ? "answered_marked" : "marked")
      : (answered ? "answered" : (updated.visited ? "not_answered" : "not_visited"));
    setAttempt((previous) => previous ? {
      ...previous,
      questions: previous.questions.map((item) => item.id === updated.id ? updated : item),
    } : previous);
    const save = saveQueue.current.then(async () => {
      await request(`/attempts/${attempt.id}/questions/${question.id}`, {
        method: "PUT",
        body: JSON.stringify({
          response: updated.response,
          visited: updated.visited,
          marked_for_review: updated.marked_for_review,
          time_spent_seconds: spent,
        }),
      });
    });
    saveQueue.current = save.catch((err: Error) => {
      setError((err as Error).message);
    });
    await saveQueue.current;
  }

  async function move(next: number, mark = false) {
    if (!attempt || !currentQuestion) return;
    const active = attempt.questions[selected];
    await saveQuestion(active, {
      visited: true,
      marked_for_review: mark ? true : active.marked_for_review,
    }, elapsed);
    setElapsed(0);
    setSelected(Math.max(0, Math.min(next, attempt.questions.length - 1)));
    setActiveSection(attempt.questions[Math.max(0, Math.min(next, attempt.questions.length - 1))].subject === "General Aptitude" ? "GA" : "CS");
  }

  async function submitExam() {
    if (!attempt || submitting.current) return;
    submitting.current = true;
    setBusy(true);
    try {
      if (currentQuestion) {
        await saveQuestion(currentQuestion, { visited: true }, elapsed);
        setElapsed(0);
      }
      await request(`/attempts/${attempt.id}/submit`, { method: "POST" });
      const finalResult = await request<Result>(`/attempts/${attempt.id}/results`);
      localStorage.removeItem("activeAttempt");
      localStorage.setItem("lastAttempt", attempt.id);
      setResult(finalResult);
      setAttempt((previous) => previous ? { ...previous, status: "submitted" } : previous);
      setReportQuestionId(attempt.questions[0]?.id || "");
      setPage("result");
    } catch (err) {
      submitting.current = false;
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function toggleAdaptive(value: boolean, weakTopics: string[] = []) {
    setAdaptive(value);
    setWeakTopics(weakTopics);
    try {
      await request("/preferences/adaptive", {
        method: "PUT",
        body: JSON.stringify({ enabled: value, weak_topics: weakTopics }),
      });
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function showReview() {
    try {
      setReviewData(await request<ReviewData>("/review"));
      setPage("review");
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function openAnalysis() {
    await loadAnalysis();
    setPage("analysis");
  }

  async function openSolutions() {
    if (!attempt) return;
    try {
      await request(`/attempts/${attempt.id}/solutions`);
      setPage("solutions");
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function reportWrongQuestion() {
    if (!attempt || !reportQuestionId || reportText.trim().length < 3) return;
    try {
      await request(`/attempts/${attempt.id}/questions/${reportQuestionId}/report`, {
        method: "POST",
        body: JSON.stringify({ reason: reportText }),
      });
      setReportText("");
      setError("Question report submitted.");
    } catch (err) {
      setError((err as Error).message);
    }
  }

  async function calculate() {
    try {
      const { evaluate } = await import("mathjs");
      setCalculatorValue(String(evaluate(calculatorValue)));
    } catch {
      setError("Invalid calculator expression.");
    }
  }

  function displayTime(value: number) {
    const hrs = Math.floor(value / 3600);
    const mins = Math.floor((value % 3600) / 60);
    const secs = value % 60;
    return `${hrs ? `${hrs}:` : ""}${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }

  function updateAnswer(question: Question, response: string | string[]) {
    void saveQuestion(question, { response, visited: true });
  }

  const loadSolutions = useCallback(async () => {
    if (!attempt?.id) throw new Error("No submitted exam is selected.");
    return request<{ solutions: {
      id: string; number: number; stem: string; options: Record<string, string>; answer: unknown;
      solution_steps: string[]; topic: string; your_response: unknown; time_spent_seconds: number;
    }[] }>(`/attempts/${attempt.id}/solutions`);
  }, [attempt?.id]);

  function switchSection(section: "GA" | "CS") {
    setActiveSection(section);
    const index = attempt?.questions.findIndex((question) =>
      (question.subject === "General Aptitude" ? "GA" : "CS") === section,
    ) ?? -1;
    if (index >= 0) void move(index);
  }

  function renderHeader() {
    return (
      <header className="topbar">
        <button className="brand" onClick={() => setPage("dashboard")}>CS Mock Exam</button>
        <nav aria-label="Main navigation">
          <button onClick={() => setPage("dashboard")}>Dashboard</button>
          <button onClick={() => setPage("instructions")}>Instructions</button>
          <button onClick={() => void openAnalysis()}>Analysis</button>
          <button onClick={() => void showReview()}>Review queue</button>
        </nav>
        <span className="api-indicator">{API.replace("/api", "")}</span>
        <button className="sign-out" onClick={handleSignOut}>Sign out</button>
      </header>
    );
  }

  if (!authenticated) {
    return (
      <div className="signin-shell">
        <main className="signin-main">
          <section className="signin-card" aria-labelledby="signin-title">
            <div className="signin-mark" aria-hidden="true">CS</div>
            <p className="signin-eyebrow">CS MOCK EXAM</p>
            <h1 id="signin-title">Welcome back</h1>
            <p className="signin-copy">Enter the deployment shared password to continue. This app has no per-user accounts; everyone who signs in shares the same exam workspace.</p>
            <form onSubmit={(event) => void handleSignIn(event)}>
              <label htmlFor="shared-password">Shared password</label>
              <input
                id="shared-password"
                type="password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                autoComplete="current-password"
                autoFocus
                required
              />
              {signInError && <p className="signin-error" role="alert">{signInError}</p>}
              <button className="primary signin-submit" type="submit" disabled={signingIn || !password}>
                {signingIn ? "Signing in…" : "Sign in"}
              </button>
            </form>
            <p className="signin-footnote">Your session is kept only for this browser tab. Keep the shared password private.</p>
          </section>
        </main>
      </div>
    );
  }

  return (
    <div className="app-shell">
      {renderHeader()}
      {error && <div className={`alert ${error.includes("submitted") ? "success" : ""}`} role="alert">{error}<button onClick={() => setError("")}>Dismiss</button></div>}
      <main>
        {page === "dashboard" && (
          <section className="page">
            <h1>Computer Science Mock Exam</h1>
            <p className="muted">Practice with original, independently verified questions aligned to the supplied syllabus.</p>
            <div className="grid cards">
              <article className="card">
                <h2>Full mock</h2>
                <p>65 questions · 100 marks · 180 minutes</p>
                <button className="primary" disabled={busy} onClick={() => void begin("full")}>
                  {busy
                    ? `Preparing verified questions… ${generationProgress.current}/${generationProgress.total}`
                    : "Start full mock"}
                </button>
              </article>
              <article className="card">
                <h2>Subject or topic test</h2>
                {subjects.length === 0 && (
                  <div>
                    <p className="muted">Load the syllabus and papers to populate the subject and topic lists.</p>
                    <button className="primary" disabled={loadingCorpus || busy} onClick={() => void loadCorpus()}>
                      {loadingCorpus ? "Loading syllabus and papers…" : "Load subjects and topics"}
                    </button>
                  </div>
                )}
                <label>Subject
                  <select disabled={subjects.length === 0 || loadingCorpus} value={selectedSubject} onChange={(event) => setSelectedSubject(event.target.value)}>
                    <option value="">Choose a subject</option>
                    {subjects.map((subject) => <option key={subject} value={subject}>{subject}</option>)}
                  </select>
                </label>
                <label>Topic
                  <select disabled={topics.length === 0 || loadingCorpus} value={selectedTopic} onChange={(event) => setSelectedTopic(event.target.value)}>
                    <option value="">Choose a topic</option>
                    {topics.map(({ subject, topic }) => <option key={`${subject}:${topic}`} value={topic}>{subject}: {topic}</option>)}
                  </select>
                </label>
                <div className="button-row">
                  <button disabled={busy || !selectedSubject} onClick={() => void begin("subject", selectedSubject)}>Subject test</button>
                  <button disabled={busy || !selectedTopic} onClick={() => void begin("topic", selectedTopic)}>Topic test</button>
                </div>
              </article>
            </div>
            <label className="adaptive-toggle">
              <input type="checkbox" checked={adaptive} onChange={(event) => void toggleAdaptive(event.target.checked, result?.weak_areas.map(([topic]) => topic) || weakTopics)} />
              Give weak topics more weight in the next mock
            </label>
            {localStorage.getItem("activeAttempt") && <button onClick={() => {
              const id = localStorage.getItem("activeAttempt");
              if (id) request<Attempt>(`/attempts/${id}`).then((saved) => {
                setAttempt(saved); setSeconds(saved.remaining_seconds); setPage("exam");
              }).catch((err) => setError(err.message));
            }}>Resume saved exam</button>}
            {localStorage.getItem("activeGeneration") && !busy && (
              <button onClick={() => void resumeGeneration()}>Resume mock generation</button>
            )}
            <div className="stats-row">
              <Stat label="Source questions" value={analysis?.profile.source_question_count ?? "—"} />
              <Stat label="Needs review" value={analysis?.questions.review_required ?? "—"} />
              <Stat label="Out of syllabus" value={analysis?.questions.out_of_syllabus ?? "—"} />
            </div>
            <p className="muted small">Generation requires the configured LLM provider. No question is shown unless it passes answer, syllabus, duplicate, and independent-solver checks.</p>
          </section>
        )}
        {page === "instructions" && <Instructions onStart={() => void begin("full")} disabled={busy} />}
        {page === "analysis" && <AnalysisPage data={analysis} onReview={() => void showReview()} />}
        {page === "review" && <ReviewPage data={reviewData} onRefresh={showReview} />}
        {page === "exam" && attempt && currentQuestion && (
          <section className="exam-layout">
            <div className="exam-toolbar">
              <div className="section-tabs">
                <button className={activeSection === "GA" ? "selected" : ""} onClick={() => switchSection("GA")}>General Aptitude</button>
                <button className={activeSection === "CS" ? "selected" : ""} onClick={() => switchSection("CS")}>Computer Science</button>
              </div>
              <div className={`timer ${seconds < 300 ? "danger" : ""}`} aria-live="polite">Time left: {displayTime(seconds)}</div>
              <button onClick={() => setCalculatorOpen((open) => !open)}>Scientific calculator</button>
            </div>
            <div className="exam-columns">
              <section className="question-panel">
                <div className="question-heading">
                  <strong>Question {currentQuestion.number}</strong>
                  <span>{currentQuestion.marks} mark{currentQuestion.marks === 1 ? "" : "s"} · {currentQuestion.question_type}</span>
                </div>
                <p className="question-stem">{currentQuestion.stem}</p>
                {currentQuestion.question_type === "MCQ" && <OptionList question={currentQuestion} onChange={updateAnswer} />}
                {currentQuestion.question_type === "MSQ" && <OptionList question={currentQuestion} multiple onChange={updateAnswer} />}
                {currentQuestion.question_type === "NAT" && (
                  <div className="nat-input">
                    <label htmlFor="nat">Numerical answer</label>
                    <input id="nat" inputMode="decimal" value={String(currentQuestion.response || "")} onChange={(event) => updateAnswer(currentQuestion, event.target.value)} />
                    <div className="keypad">
                      {["7", "8", "9", "4", "5", "6", "1", "2", "3", "-", "0", ".", "⌫"].map((key) => (
                        <button key={key} onClick={() => {
                          const value = String(currentQuestion.response || "");
                          updateAnswer(currentQuestion, key === "⌫" ? value.slice(0, -1) : `${value}${key}`);
                        }}>{key}</button>
                      ))}
                    </div>
                  </div>
                )}
                <div className="question-actions">
                  <button className="primary" onClick={() => void move(selected + 1)}>Save &amp; Next</button>
                  <button onClick={() => void move(selected + 1, true)}>Mark for Review &amp; Next</button>
                  <button onClick={() => void saveQuestion(currentQuestion, { response: null, visited: true })}>Clear Response</button>
                  <button className="danger-button" onClick={() => void submitExam()} disabled={busy}>Submit</button>
                </div>
              </section>
              <aside className="palette-panel">
                <h2>Question palette</h2>
                <div className="palette-legend">
                  <span><i className="state not_visited" />Not visited</span>
                  <span><i className="state not_answered" />Not answered</span>
                  <span><i className="state answered" />Answered</span>
                  <span><i className="state marked" />Marked for review</span>
                  <span><i className="state answered_marked" />Answered &amp; marked</span>
                </div>
                <div className="palette-grid">
                  {sectionQuestions.map((question) => {
                    const globalIndex = attempt.questions.findIndex((item) => item.id === question.id);
                    return <button key={question.id} className={`palette-item ${question.state} ${selected === globalIndex ? "current" : ""}`} onClick={() => void move(globalIndex)}>{question.number}</button>;
                  })}
                </div>
                <p className="muted small">Autosave is on. You can resume this exam after refreshing the page.</p>
              </aside>
            </div>
            {calculatorOpen && (
              <div className="calculator card">
                <div className="calculator-head"><strong>Scientific calculator</strong><button onClick={() => setCalculatorOpen(false)}>Close</button></div>
                <input aria-label="Calculator expression" value={calculatorValue} onChange={(event) => setCalculatorValue(event.target.value)} onKeyDown={(event) => {
                  if (event.key === "Enter") void calculate();
                }} />
                <div className="keypad calc-keys">
                  {["sin(", "cos(", "tan(", "sqrt(", "log(", "(", ")", "^", "7", "8", "9", "/", "4", "5", "6", "*", "1", "2", "3", "-", "0", ".", "=", "+"].map((key) => (
                    <button key={key} onClick={() => {
                      if (key === "=") {
                        void calculate();
                      } else setCalculatorValue((value) => `${value}${key}`);
                    }}>{key}</button>
                  ))}
                  <button onClick={() => setCalculatorValue("")}>Clear</button>
                  <button onClick={() => setCalculatorValue((value) => value.slice(0, -1))}>⌫</button>
                </div>
              </div>
            )}
          </section>
        )}
        {page === "result" && result && (
          <ResultPage
            result={result}
            adaptive={adaptive}
            onAdaptive={() => void toggleAdaptive(true, result.weak_areas.map(([topic]) => topic))}
            onSolutions={() => void openSolutions()}
            questionIds={attempt?.questions.map((question) => question.id) || []}
            reportQuestionId={reportQuestionId}
            onReportQuestionChange={setReportQuestionId}
            reportText={reportText}
            onReportTextChange={setReportText}
            onReport={() => void reportWrongQuestion()}
          />
        )}
        {page === "solutions" && <SolutionsPage load={loadSolutions} />}
      </main>
      <footer>Practice platform · Use of source papers is limited to analysis and review.</footer>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: number | string }) {
  return <div className="stat"><strong>{value}</strong><span>{label}</span></div>;
}

function Instructions({ onStart, disabled }: { onStart: () => void; disabled: boolean }) {
  return <section className="page narrow">
    <h1>Instructions</h1>
    <ul>
      <li>The full mock contains 65 questions for 100 marks and 180 minutes.</li>
      <li>General Aptitude: 10 questions (five 1-mark and five 2-mark), totaling 15 marks.</li>
      <li>Computer Science: 55 questions (25 one-mark and 30 two-mark), totaling 85 marks; Engineering Mathematics is allocated 13 marks.</li>
      <li>MCQ incorrect answers incur one-third negative marks for 1-mark questions and two-thirds for 2-mark questions. MSQ and NAT have no negative marking.</li>
      <li>There is no partial credit. Answered and marked-for-review questions are evaluated.</li>
      <li>Your responses save automatically. The timer submits the exam when it reaches zero.</li>
      <li>Correct answers and solutions remain hidden until submission.</li>
    </ul>
    <button className="primary" onClick={onStart} disabled={disabled}>Start full mock</button>
  </section>;
}

function OptionList({ question, multiple = false, onChange }: {
  question: Question; multiple?: boolean; onChange: (question: Question, response: string | string[]) => void;
}) {
  const selected = Array.isArray(question.response) ? question.response : question.response ? [question.response] : [];
  return <fieldset className="options">
    <legend>{multiple ? "Select all correct options" : "Select one option"}</legend>
    {Object.entries(question.options).map(([key, text]) => (
      <label key={key} className="option">
        <input
          type={multiple ? "checkbox" : "radio"}
          name={`q-${question.id}`}
          checked={selected.includes(key)}
          onChange={(event) => {
            if (multiple) {
              onChange(question, event.target.checked ? [...selected, key] : selected.filter((item) => item !== key));
            } else onChange(question, key);
          }}
        />
        <span><strong>({key})</strong> {text}</span>
      </label>
    ))}
  </fieldset>;
}

function AnalysisPage({ data, onReview }: { data: Analysis | null; onReview: () => void }) {
  if (!data) return <section className="page"><h1>Analysis</h1><p>Loading analysis…</p></section>;
  const entries = Object.entries(data.profile.topic_weightage).sort((a, b) => b[1] - a[1]);
  return <section className="page">
    <h1>Exam pattern analysis</h1>
    <p className="muted">Profile {data.profile.profile_id || "not yet built"} · Based on {data.profile.source_question_count} in-syllabus, classifiable PYQs.</p>
    <div className="stats-row">
      <Stat label="Documents indexed" value={data.documents.total} />
      <Stat label="Questions extracted" value={data.questions.total} />
      <Stat label="Needs review" value={data.questions.review_required} />
      <Stat label="Out of syllabus / unclassified" value={data.questions.out_of_syllabus} />
    </div>
    <h2>Weighted topic coverage</h2>
    {entries.length ? <div className="table-wrap"><table><thead><tr><th>Subject / topic</th><th>Recent-year weighted share</th><th>Share</th></tr></thead><tbody>
      {entries.map(([topic, weight]) => <tr key={topic}><td>{topic}</td><td><div className="bar"><span style={{ width: `${weight * 100}%` }} /></div></td><td>{(weight * 100).toFixed(1)}%</td></tr>)}
    </tbody></table></div> : <p>No eligible PYQ profile is available yet. Run ingestion and resolve review items.</p>}
    <h2>Question type and marks mix by topic</h2>
    <div className="table-wrap"><table><thead><tr><th>Topic</th><th>Type : marks</th><th>Difficulty counts</th><th>Skill counts</th></tr></thead><tbody>
      {Object.keys(data.profile.type_and_marks_by_topic).map((topic) => <tr key={topic}>
        <td>{topic}</td>
        <td>{JSON.stringify(data.profile.type_and_marks_by_topic[topic])}</td>
        <td>{JSON.stringify(data.profile.difficulty_by_topic[topic] || {})}</td>
        <td>{JSON.stringify(data.profile.skill_by_topic[topic] || {})}</td>
      </tr>)}
    </tbody></table></div>
    <h2>Recurring concept combinations</h2>
    <ol>{data.profile.recurring_concept_combinations.map(([label, count]) => <li key={label}>{label} · weight {count.toFixed(3)}</li>)}</ol>
    <h2>Distractor styles</h2>
    {data.profile.distractor_styles.length
      ? <ul>{data.profile.distractor_styles.map(([label, count]) => <li key={label}>{label} · weight {count.toFixed(3)}</li>)}</ul>
      : <p>Unavailable because distractor keys have not been manually reviewed.</p>}
    <h2>NAT answer formats</h2>
    <p>{JSON.stringify(data.profile.nat_answer_formats)}</p>
    <h2>Generation audit</h2>
    <p>Accepted: {data.generation.accepted} · Rejected: {data.generation.rejected} · Duplicates caught: {data.generation.duplicates_caught} · Estimated API cost: ${data.generation.estimated_api_cost_usd.toFixed(6)}</p>
    <ul>{data.profile.limitations?.map((item) => <li key={item}>{item}</li>)}</ul>
    <button onClick={onReview}>Open review queue</button>
  </section>;
}

function ReviewPage({ data, onRefresh }: { data: ReviewData | null; onRefresh: () => Promise<void> }) {
  const [documentId, setDocumentId] = useState<number | null>(null);
  const [detail, setDetail] = useState<ReviewDetail | null>(null);
  const [pageNumber, setPageNumber] = useState(1);
  const [ranges, setRanges] = useState<ExpectedRange[]>([]);
  const [session, setSession] = useState(1);
  const [number, setNumber] = useState(1);
  const [section, setSection] = useState<"GA" | "CS">("CS");
  const [stem, setStem] = useState("");
  const [attested, setAttested] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");

  useEffect(() => {
    if (!data?.documents.length) {
      setDocumentId(null);
    } else if (documentId === null || !data.documents.some((document) => document.id === documentId)) {
      setDocumentId(data.documents[0].id);
    }
  }, [data, documentId]);

  useEffect(() => {
    if (documentId === null) {
      setDetail(null);
      return;
    }
    let active = true;
    setDetail(null);
    setAttested(false);
    request<ReviewDetail>(`/review/documents/${documentId}`).then((loaded) => {
      if (!active) return;
      setDetail(loaded);
      setPageNumber((current) => Math.min(current, Math.max(loaded.document.pages, 1)));
      const manifest = loaded.expected_questions.length
        ? loaded.expected_questions
        : loaded.questions
          .filter((question) => question.number !== null)
          .map((question) => ({
            session: question.session || 1,
            exam_section: question.exam_section,
            number: question.number as number,
          }));
      const grouped = new Map<string, ExpectedRange>();
      for (const question of manifest) {
        const key = `${question.session}:${question.exam_section}`;
        const existing = grouped.get(key);
        grouped.set(key, {
          session: question.session,
          exam_section: question.exam_section,
          first: existing ? Math.min(existing.first, question.number) : question.number,
          last: existing ? Math.max(existing.last, question.number) : question.number,
        });
      }
      setRanges([...grouped.values()].sort((left, right) =>
        left.session - right.session || left.exam_section.localeCompare(right.exam_section),
      ));
    }).catch((err) => {
      if (active) setMessage((err as Error).message);
    });
    return () => { active = false; };
  }, [documentId]);

  function updateRange(index: number, values: Partial<ExpectedRange>) {
    setRanges((current) => current.map((range, item) => item === index ? { ...range, ...values } : range));
    setAttested(false);
  }

  async function reloadDetail() {
    if (documentId === null) return;
    const loaded = await request<ReviewDetail>(`/review/documents/${documentId}`);
    setDetail(loaded);
  }

  async function togglePageReview() {
    if (!detail) return;
    setBusy(true);
    setMessage("");
    try {
      const reviewed = !detail.reviewed_pages.includes(pageNumber);
      const response = await request<{ reviewed_pages: number[] }>(
        `/review/documents/${detail.document.id}/pages/${pageNumber}`,
        { method: "PUT", body: JSON.stringify({ reviewed }) },
      );
      setDetail({ ...detail, reviewed_pages: response.reviewed_pages });
      setAttested(false);
    } catch (err) {
      setMessage((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function addQuestion() {
    if (!detail || stem.trim().length < 15) return;
    setBusy(true);
    setMessage("");
    try {
      const response = await request<{ added: boolean }>(
        `/review/documents/${detail.document.id}/questions`,
        {
          method: "POST",
          body: JSON.stringify({
            session,
            number,
            exam_section: section,
            page: pageNumber,
            stem: stem.trim(),
          }),
        },
      );
      setStem("");
      setNumber((current) => Math.min(current + 1, 100));
      setMessage(response.added ? "Transcribed question saved to the no-repeat corpus." : "That transcription is already indexed.");
      await reloadDetail();
      setAttested(false);
    } catch (err) {
      setMessage((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function completeReview() {
    if (!detail || !attested) return;
    const expectedQuestions = ranges.flatMap((range) => {
      if (
        !Number.isInteger(range.session) || range.session < 1 || range.session > 10
        || !Number.isInteger(range.first) || !Number.isInteger(range.last)
        || range.first < 1 || range.last > 100 || range.first > range.last
      ) return [];
      return Array.from({ length: range.last - range.first + 1 }, (_, offset) => ({
        session: range.session,
        exam_section: range.exam_section,
        number: range.first + offset,
      }));
    });
    setBusy(true);
    setMessage("");
    try {
      const result = await request<{ status: string; expected_questions: number }>(
        `/review/documents/${detail.document.id}/complete`,
        { method: "POST", body: JSON.stringify({ expected_questions: expectedQuestions }) },
      );
      setMessage(`Document verified against ${result.expected_questions} expected questions.`);
      setAttested(false);
      await onRefresh();
    } catch (err) {
      setMessage((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const currentPageReviewed = detail?.reviewed_pages.includes(pageNumber) ?? false;
  const questionsOnPage = detail?.questions.filter((question) => question.source_page === pageNumber) ?? [];
  const unreviewedCount = detail
    ? Math.max(detail.document.pages - new Set(detail.reviewed_pages).size, 0)
    : 0;

  return <section className="page">
    <h1>Ingestion review queue</h1>
    {!data ? <p>Loading…</p> : <>
      <h2>Documents needing OCR / review ({data.documents.length})</h2>
      {data.documents.length === 0 ? <p>All source documents are indexed.</p> : <>
        <label>Source document
          <select value={documentId ?? ""} onChange={(event) => setDocumentId(Number(event.target.value))}>
            {data.documents.map((item) => <option key={item.id} value={item.id}>
              {item.year || "Unknown year"} · {item.path.split(/[\\/]/).pop()} · {item.status}
            </option>)}
          </select>
        </label>
        {detail && <div className="document-review">
          <p className="muted">{detail.document.path}</p>
          <p>Page review: {detail.document.pages - unreviewedCount} / {detail.document.pages} · {unreviewedCount} page(s) left</p>
          <div className="review-page-controls">
            <button disabled={pageNumber <= 1} onClick={() => setPageNumber((current) => current - 1)}>Previous page</button>
            <label>Page
              <input
                type="number"
                min={1}
                max={detail.document.pages}
                value={pageNumber}
                onChange={(event) => setPageNumber(Math.max(1, Math.min(Number(event.target.value) || 1, detail.document.pages)))}
              />
            </label>
            <span>of {detail.document.pages}</span>
            <button disabled={pageNumber >= detail.document.pages} onClick={() => setPageNumber((current) => current + 1)}>Next page</button>
            <button disabled={busy} onClick={() => void togglePageReview()}>
              {currentPageReviewed ? "Undo page review" : "Mark page reviewed"}
            </button>
          </div>
          <AuthenticatedImage
            className="document-page-image"
            path={`/review/documents/${detail.document.id}/pages/${pageNumber}/image`}
            alt={`${detail.document.path} page ${pageNumber}`}
            loading="eager"
          />
          <h3>Extracted questions on page {pageNumber}</h3>
          {questionsOnPage.length
            ? <ul>{questionsOnPage.map((question) => <li key={question.id}>
              Session {question.session ?? "?"} · {question.exam_section} Q{question.number ?? "?"}
              {" · "}{question.has_indexable_stem ? "readable" : "needs transcription"}
              {question.manually_transcribed ? " · manually transcribed" : ""}
              <p className="review-stem">{question.stem}</p>
            </li>)}</ul>
            : <p>No question was extracted from this page. Confirm whether the page contains a question before marking it reviewed.</p>}

          <details>
            <summary>Add a missing or corrected question transcription</summary>
            <div className="manual-question-form">
              <label>Session
                <input type="number" min={1} max={10} value={session} onChange={(event) => setSession(Number(event.target.value))} />
              </label>
              <label>Question number
                <input type="number" min={1} max={100} value={number} onChange={(event) => setNumber(Number(event.target.value))} />
              </label>
              <label>Section
                <select value={section} onChange={(event) => setSection(event.target.value as "GA" | "CS")}>
                  <option value="GA">General Aptitude (GA)</option>
                  <option value="CS">Computer Science (CS)</option>
                </select>
              </label>
              <label>Question stem as printed
                <textarea minLength={15} maxLength={20000} rows={6} value={stem} onChange={(event) => setStem(event.target.value)} />
              </label>
              <button disabled={busy || stem.trim().length < 15} onClick={() => void addQuestion()}>
                Save transcription
              </button>
            </div>
          </details>

          <h3>Expected question ranges</h3>
          <p className="muted">Suggested ranges come from OCR. Check them against the paper, then add or adjust ranges for every session and section.</p>
          {ranges.map((range, index) => <div className="expected-range" key={`${range.session}-${range.exam_section}-${index}`}>
            <label>Session
              <input type="number" min={1} max={10} value={range.session} onChange={(event) => updateRange(index, { session: Number(event.target.value) })} />
            </label>
            <label>Section
              <select value={range.exam_section} onChange={(event) => updateRange(index, { exam_section: event.target.value as "GA" | "CS" })}>
                <option value="GA">GA</option>
                <option value="CS">CS</option>
              </select>
            </label>
            <label>First
              <input type="number" min={1} max={100} value={range.first} onChange={(event) => updateRange(index, { first: Number(event.target.value) })} />
            </label>
            <label>Last
              <input type="number" min={1} max={100} value={range.last} onChange={(event) => updateRange(index, { last: Number(event.target.value) })} />
            </label>
            <button onClick={() => {
              setRanges((current) => current.filter((_, item) => item !== index));
              setAttested(false);
            }}>Remove range</button>
          </div>)}
          <button onClick={() => {
            setRanges((current) => [...current, {
              session: 1,
              exam_section: "CS",
              first: 1,
              last: 1,
            }]);
            setAttested(false);
          }}>Add expected range</button>
          <label className="review-attestation">
            <input type="checkbox" checked={attested} onChange={(event) => setAttested(event.target.checked)} />
            I reviewed every page and verified the expected sessions, sections, and question numbers against this source.
          </label>
          <button className="primary" disabled={busy || !attested || unreviewedCount > 0} onClick={() => void completeReview()}>
            {busy ? "Saving review…" : "Complete document review"}
          </button>
          {message && <p className="review-message" role="status">{message}</p>}
        </div>}
      </>}
      <h2>Low-confidence or incomplete questions ({data.questions.length})</h2>
      <div className="review-list">{data.questions.slice(0, 100).map((item, index) => (
        <article className="card" key={index}>
          <strong>{String(item.year || "Year unknown")} · Q{String(item.number)} · {String(item.question_type)} · confidence {String(item.parse_confidence)}</strong>
          <p>{String(item.stem)}</p>
          <p className="muted">Section: {String(item.exam_section || "CS")} · Topic: {String(item.topic)} · In syllabus: {String(item.in_syllabus)} · Page: {String(item.source_page || "unknown")}</p>
          <p className="muted">Review: {(item.review_reasons as string[]).join("; ")}</p>
          {Boolean(item.source_document_id && item.source_page) && <details>
            <summary>View original PDF page</summary>
            <AuthenticatedImage
              className="source-page"
              alt={`Original question source page ${String(item.source_page)}`}
              path={`/review/questions/${String(item.id)}/page-image`}
            />
          </details>}
        </article>
      ))}</div>
    </>}
  </section>;
}

function ResultPage({ result, adaptive, onAdaptive, onSolutions, questionIds, reportQuestionId, onReportQuestionChange, reportText, onReportTextChange, onReport }: {
  result: Result;
  adaptive: boolean;
  onAdaptive: () => void;
  onSolutions: () => void;
  questionIds: string[];
  reportQuestionId: string;
  onReportQuestionChange: (value: string) => void;
  reportText: string;
  onReportTextChange: (value: string) => void;
  onReport: () => void;
}) {
  return <section className="page">
    <h1>Exam result</h1>
    <div className="stats-row result-stats">
      <Stat label="Score" value={`${result.score} / ${result.maximum_score}`} />
      <Stat label="Accuracy" value={`${(result.accuracy * 100).toFixed(1)}%`} />
      <Stat label="Attempted" value={`${result.attempted} / ${result.question_count}`} />
    </div>
    <h2>Subject breakdown</h2>
    <Breakdown rows={result.subject_breakdown} />
    <h2>Topic breakdown</h2>
    <Breakdown rows={result.topic_breakdown} />
    <h2>Weak areas</h2>
    <ul>{result.weak_areas.map(([topic, stats]) => <li key={topic}>{topic}: {stats.score} / {stats.possible} marks</li>)}</ul>
    <h2>Report a question</h2>
    <label>Question
      <select value={reportQuestionId} onChange={(event) => onReportQuestionChange(event.target.value)}>
        {questionIds.map((id, index) => <option key={id} value={id}>Question {index + 1}</option>)}
      </select>
    </label>
    <label>What appears incorrect or ambiguous?
      <textarea rows={3} value={reportText} onChange={(event) => onReportTextChange(event.target.value)} />
    </label>
    <button onClick={onReport} disabled={!reportQuestionId || reportText.trim().length < 3}>Report wrong question</button>
    <div className="button-row"><button className="primary" onClick={onSolutions}>View full solutions</button><button disabled={adaptive} onClick={onAdaptive}>{adaptive ? "Adaptive weighting enabled" : "Weight weak topics next time"}</button></div>
  </section>;
}

function Breakdown({ rows }: { rows: Record<string, { score: number; possible: number }> }) {
  return <div className="table-wrap"><table><thead><tr><th>Area</th><th>Score</th><th>Available</th></tr></thead><tbody>
    {Object.entries(rows).map(([topic, stats]) => <tr key={topic}><td>{topic}</td><td>{stats.score}</td><td>{stats.possible}</td></tr>)}
  </tbody></table></div>;
}

function SolutionsPage({ load }: { load: () => Promise<{ solutions: {
  id: string; number: number; stem: string; options: Record<string, string>; answer: unknown;
  solution_steps: string[]; topic: string; your_response: unknown; time_spent_seconds: number;
}[] }> }) {
  const [solutions, setSolutions] = useState<Awaited<ReturnType<typeof load>>["solutions"]>([]);
  const [error, setError] = useState("");
  useEffect(() => { load().then((data) => setSolutions(data.solutions)).catch((err) => setError(err.message)); }, [load]);
  return <section className="page">
    <h1>Solutions</h1>
    {error && <p role="alert">{error}</p>}
    {solutions.map((item) => <article className="solution card" key={item.id}>
      <h2>Question {item.number} · {item.topic}</h2>
      <p>{item.stem}</p>
      {Object.entries(item.options).map(([key, text]) => <p key={key}>({key}) {text}</p>)}
      <p><strong>Correct answer:</strong> {JSON.stringify(item.answer)} · <strong>Your response:</strong> {JSON.stringify(item.your_response)}</p>
      <ol>{item.solution_steps.map((step, index) => <li key={index}>{step}</li>)}</ol>
      <p className="muted">Time spent: {item.time_spent_seconds} seconds</p>
    </article>)}
  </section>;
}

export default App;
