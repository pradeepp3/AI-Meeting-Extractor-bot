"use client";

import React, { useState, useEffect, useRef } from "react";
import { io, Socket } from "socket.io-client";
import {
  Rocket,
  UploadSimple,
  FilePdf,
  FileDoc,
  CalendarBlank,
  Users,
  CheckSquare,
  Bookmark,
  Warning,
  ArrowRight,
  CaretDown,
  CaretRight,
  List,
  Hourglass,
  CheckCircle,
  Play,
  WarningOctagon,
  Sparkle
} from "@phosphor-icons/react";
import { motion, AnimatePresence } from "motion/react";

// ── TypeScript Interfaces ───────────────────────────────────

interface Deadline {
  task?: string;
  date?: string;
  assigned_to?: string;
  priority?: string;
  event_type?: string;
}

interface ActionItem {
  task?: string;
  assigned_to?: string;
  due_date?: string;
  priority?: string;
  status?: string;
}

interface Decision {
  decision?: string;
  made_by?: string;
  impact?: string;
}

interface KeyTopic {
  topic?: string;
  summary?: string;
}

interface FollowUp {
  topic?: string;
  item?: string;
  owner?: string;
  responsible?: string;
  suggested_date?: string;
}

interface Risk {
  risk?: string;
  raised_by?: string;
}

interface SyncMessage {
  message?: string;
  deadlines_added?: string[];
  actions_added?: string[];
  skipped?: string[];
}

// ── Additional Interfaces for Dynamic Meeting Types ──

interface JobRole {
  role?: string;
  location?: string;
  eligible_branches?: string[];
  cgpa_cutoff?: string;
  backlogs_allowed?: string;
  bond_years?: string;
}

interface CTCBreakdown {
  total_ctc?: string;
  base_salary?: string;
  stipend?: string;
  other_components?: string[];
}

interface SelectionProcess {
  round?: number;
  type?: string;
  description?: string;
}

interface CoreConcept {
  concept?: string;
  explanation?: string;
}

interface ReadingMaterial {
  title?: string;
  type?: string;
}

interface ExamDate {
  exam_name?: string;
  date?: string;
  event_type?: string;
  topics_covered?: string[];
}

interface PricingDiscussed {
  budget_mentioned?: string;
  pricing_model?: string;
  notes?: string;
}

interface AgreedNextStep {
  task?: string;
  owner?: string;
  date?: string;
  event_type?: string;
  priority?: string;
}

interface Results {
  meeting_summary?: string;
  participants?: string[];
  deadlines?: Deadline[];
  action_items?: ActionItem[];
  decisions?: (Decision | string)[];
  key_topics?: (KeyTopic | string)[];
  follow_ups?: (FollowUp | string)[];
  risks_mentioned?: (Risk | string)[];
  transcript?: string;
  
  // Preplacement
  company_name?: string;
  company_overview?: string;
  job_roles?: JobRole[];
  ctc_breakdown?: CTCBreakdown;
  selection_process?: SelectionProcess[];
  key_takeaways?: string[];
  contact_info?: string;

  // Academic
  lecture_topic?: string;
  instructor?: string;
  course_or_event?: string;
  core_concepts?: CoreConcept[];
  key_points?: string[];
  reading_materials?: ReadingMaterial[];
  assignment_deadlines?: Deadline[];
  exam_dates?: ExamDate[];

  // Client
  client_name?: string;
  our_team?: string[];
  client_requirements?: string[];
  client_pain_points?: string[];
  pricing_discussed?: PricingDiscussed;
  agreed_next_steps?: AgreedNextStep[];
  objections_raised?: string[];
}

interface StepState {
  status: "idle" | "running" | "done" | "error";
  message: string;
  title: string;
}

// ── Constants ────────────────────────────────────────────────

const PIPELINE_STEPS = [
  { id: "joining", label: "Joining Meeting" },
  { id: "recording", label: "Recording Audio" },
  { id: "waiting", label: "Meeting in Progress" },
  { id: "diarizing", label: "Speaker Diarization" },
  { id: "transcribing", label: "Transcribing Audio" },
  { id: "extracting", label: "Extracting Insights" },
  { id: "reporting", label: "Generating Reports" },
  { id: "calendar", label: "Calendar Sync" }
];

const INITIAL_TIMELINE: Record<string, StepState> = {
  joining: { status: "idle", message: "Waiting to start...", title: "Joining Meeting" },
  recording: { status: "idle", message: "Waiting...", title: "Recording Audio" },
  waiting: { status: "idle", message: "Waiting...", title: "Meeting in Progress" },
  diarizing: { status: "idle", message: "Waiting...", title: "Speaker Diarization" },
  transcribing: { status: "idle", message: "Waiting...", title: "Transcribing Audio" },
  extracting: { status: "idle", message: "Waiting...", title: "Extracting Insights" },
  reporting: { status: "idle", message: "Waiting...", title: "Generating Reports" },
  calendar: { status: "idle", message: "Waiting...", title: "Calendar Sync" }
};

// ── Apple Style Card Container ──────────────────────────────

interface BentoCardProps {
  children: React.ReactNode;
  className?: string;
}

function BentoCard({ children, className = "" }: BentoCardProps) {
  return (
    <div className={`bg-white border border-[#e0e0e0] rounded-[18px] p-6 md:p-8 flex flex-col gap-6 h-full ${className}`}>
      {children}
    </div>
  );
}

// ── Main Extractor Page Component ────────────────────────────

export default function Extractor() {
  const [socket, setSocket] = useState<Socket | null>(null);
  const [connected, setConnected] = useState(false);
  const [currentMode, setCurrentMode] = useState<"url" | "local">("url");
  const [selectedPlatform, setSelectedPlatform] = useState<"meet" | "zoom" | "teams">("meet");
  const [meetingUrl, setMeetingUrl] = useState("");
  const [localFile, setLocalFile] = useState<File | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [meetingType, setMeetingType] = useState<"corporate" | "preplacement" | "academic" | "client" | "auto">("auto");
  
  // Pipeline status
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState<string | null>(null);
  const [timeline, setTimeline] = useState<Record<string, StepState>>(INITIAL_TIMELINE);
  const [calendarSyncDetails, setCalendarSyncDetails] = useState<SyncMessage | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);
  
  // Results
  const [results, setResults] = useState<Results | null>(null);
  const [hasPdf, setHasPdf] = useState(false);
  const [hasDocx, setHasDocx] = useState(false);
  const [isTranscriptOpen, setIsTranscriptOpen] = useState(false);

  // Live transcript chunks received during recording
  interface LiveChunk {
    chunk_index: number;
    text: string;
    start_time: number;
    end_time: number;
    word_count: number;
  }
  const [liveChunks, setLiveChunks] = useState<LiveChunk[]>([]);
  const liveTranscriptBottomRef = useRef<HTMLDivElement>(null);
  const modeSyncLockedRef = useRef(false);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const fetchFailCountRef = useRef(0);
  const fetchFailLoggedRef = useRef(false);

  const getBackendBaseUrl = () => {
    if (typeof window !== "undefined" && window.location.port === "3000") {
      return `${window.location.protocol}//${window.location.hostname}:5000`;
    }
    return "";
  };

  // Initialize Socket.IO connection
  useEffect(() => {
    // Connect directly to the Flask port (5000) in dev mode to bypass Next.js dev proxy resets
    const isDev = typeof window !== "undefined" && window.location.port === "3000";
    const socketUrl = isDev
      ? `${window.location.protocol}//${window.location.hostname}:5000`
      : "";
    const socketInstance = io(socketUrl, {
      transports: ["polling", "websocket"]
    });

    socketInstance.on("connect", () => {
      setConnected(true);
    });

    socketInstance.on("disconnect", () => {
      setConnected(false);
    });

    // Handle real-time status updates from the pipeline
    socketInstance.on("status_update", (data: { step: string; message: string; status: "running" | "done" | "error"; title?: string }) => {
      setRunning(true);
      setTimeline(prev => {
        const currentStep = prev[data.step];
        if (!currentStep) return prev;
        
        const updated = {
          ...prev,
          [data.step]: {
            ...currentStep,
            status: data.status,
            message: data.message,
            title: data.title || currentStep.title
          }
        };
        return updated;
      });

      // Special parsing for calendar status data
      if (data.step === "calendar" && data.status === "done") {
        if (data.message && typeof data.message === "object") {
          setCalendarSyncDetails(data.message as SyncMessage);
        }
      }
    });

    // Handle bot pipeline completion
    socketInstance.on("bot_complete", (completeResults: Results) => {
      setResults(completeResults);
      setRunning(false);
      setStatus("complete");
      setError(null);
    });

    // Handle bot pipeline error
    socketInstance.on("bot_error", (data: { error: string }) => {
      setError(data.error);
      setRunning(false);
      setStatus("error");
    });

    // Sync state on fresh load / reconnect
    socketInstance.on("state_sync", (state: { 
      running: boolean; 
      status: string; 
      results: Results | null; 
      has_pdf: boolean; 
      has_docx: boolean; 
      error: string | null;
      timeline?: Record<string, StepState>;
      mode?: "url" | "local";
    }) => {
      setRunning(state.running);
      setStatus(state.status);
      setResults(state.results);
      setHasPdf(state.has_pdf);
      setHasDocx(state.has_docx);
      setError(state.error);
      if (state.timeline) {
        setTimeline(state.timeline);
      }
      if (state.mode) {
        if (state.mode === "local") {
          modeSyncLockedRef.current = true;
          setCurrentMode("local");
        } else if (!modeSyncLockedRef.current) {
          setCurrentMode("url");
        }
      }

      if (state.running) {
        fetchStatus();
      }
    });

    // Handle live transcript chunks from the background worker
    socketInstance.on("live_transcript_chunk", (data: {
      chunk_index: number;
      text: string;
      start_time: number;
      end_time: number;
      word_count: number;
    }) => {
      setLiveChunks(prev => {
        // Avoid duplicates (reconnect replay)
        const exists = prev.some(c => c.chunk_index === data.chunk_index);
        if (exists) return prev;
        const updated = [...prev, data].sort((a, b) => a.chunk_index - b.chunk_index);
        return updated;
      });
      // Auto-scroll to bottom of live transcript
      setTimeout(() => {
        liveTranscriptBottomRef.current?.scrollIntoView({ behavior: "smooth" });
      }, 100);
    });

    setSocket(socketInstance);

    return () => {
      socketInstance.disconnect();
    };
  }, []);

  // Fallback polling with exponential backoff when backend is unreachable
  useEffect(() => {
    let timeoutId: any;
    let cancelled = false;

    const poll = async () => {
      if (cancelled) return;
      await fetchStatus();
      if (cancelled) return;

      const fails = fetchFailCountRef.current;
      // Stop polling entirely after 10 consecutive failures
      if (fails >= 10) return;
      // Backoff: 3s normal → 10s after 3 fails → 30s after 6 fails
      const delay = fails >= 6 ? 30000 : fails >= 3 ? 10000 : 3000;
      timeoutId = setTimeout(poll, delay);
    };

    if (running) {
      // Reset failure state when pipeline starts
      fetchFailCountRef.current = 0;
      fetchFailLoggedRef.current = false;
      setBackendOffline(false);
      poll();
    }
    return () => {
      cancelled = true;
      if (timeoutId) clearTimeout(timeoutId);
    };
  }, [running]);

  // Fetch current detailed status with failure tracking
  const fetchStatus = async () => {
    try {
      const res = await fetch(`${getBackendBaseUrl()}/status`);
      if (res.ok) {
        const data = await res.json();
        // Backend is back online — reset failure tracking
        if (fetchFailCountRef.current > 0) {
          console.log("[Status] Backend reconnected after", fetchFailCountRef.current, "failures");
        }
        fetchFailCountRef.current = 0;
        fetchFailLoggedRef.current = false;
        setBackendOffline(false);

        setRunning(data.running);
        setStatus(data.status);
        setResults(data.results);
        setHasPdf(data.has_pdf);
        setHasDocx(data.has_docx);
        setError(data.error);
        if (data.timeline) {
          setTimeline(data.timeline);
        }
        if (data.mode) {
          if (data.mode === "local") {
            modeSyncLockedRef.current = true;
            setCurrentMode("local");
          } else if (!modeSyncLockedRef.current) {
            setCurrentMode("url");
          }
        }
      }
    } catch {
      fetchFailCountRef.current += 1;
      const fails = fetchFailCountRef.current;
      // Only log the first failure and every 10th after that
      if (!fetchFailLoggedRef.current) {
        console.warn("[Status] Backend unreachable — will retry with backoff");
        fetchFailLoggedRef.current = true;
      } else if (fails % 10 === 0) {
        console.warn(`[Status] Backend still unreachable (${fails} failures)`);
      }
      if (fails >= 5) {
        setBackendOffline(true);
      }
    }
  };

  // Auto-detect platform from URL input
  const handleUrlChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const url = e.target.value;
    setMeetingUrl(url);

    const urlLower = url.toLowerCase();
    if (urlLower.includes("meet.google.com")) {
      setSelectedPlatform("meet");
    } else if (urlLower.includes("zoom.us") || urlLower.includes("zoom.com")) {
      setSelectedPlatform("zoom");
    } else if (urlLower.includes("teams.microsoft.com") || urlLower.includes("teams.live.com")) {
      setSelectedPlatform("teams");
    }
  };

  // Submit Handler
  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (running) return;

    setError(null);
    setResults(null);
    setCalendarSyncDetails(null);
    setTimeline(INITIAL_TIMELINE);
    setLiveChunks([]);  // Reset live transcript on new run

    try {
      if (currentMode === "url") {
        modeSyncLockedRef.current = false;
        if (!meetingUrl.trim()) return;

        setRunning(true);
        const res = await fetch(`${getBackendBaseUrl()}/run`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url: meetingUrl.trim(),
            platform: selectedPlatform,
            meeting_type: meetingType,
          })
        });

        const data = await res.json();
        if (!res.ok) {
          setError(data.error || "Failed to start meeting bot");
          setRunning(false);
        }
      } else {
        modeSyncLockedRef.current = true;
        if (!localFile) {
          setError("Please select or drop an audio file.");
          return;
        }

        setRunning(true);
        const formData = new FormData();
        formData.append("file", localFile);
        formData.append("meeting_type", meetingType);

        const res = await fetch(`${getBackendBaseUrl()}/upload`, {
          method: "POST",
          body: formData
        });

        const data = await res.json();
        if (!res.ok) {
          setError(data.error || "Failed to upload file");
          setRunning(false);
        }
      }
    } catch (err: any) {
      setError("Network connection failure: " + err.message);
      setRunning(false);
    }
  };

  // Drag and Drop files
  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setLocalFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      setLocalFile(e.target.files[0]);
    }
  };

  return (
    <div className="py-20 md:py-24 px-6 md:px-12 lg:px-16 flex flex-col gap-10 bg-white max-w-6xl mx-auto">
      {/* ── Page Title ────────────────────────────────────────── */}
      <div className="flex flex-col gap-2">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-[11px] bg-[#f5f5f7] border border-[#e0e0e0] flex items-center justify-center text-[#0066cc]">
            <Rocket size={18} weight="fill" />
          </div>
          <h1 className="text-[28px] md:text-[34px] font-semibold tracking-tight text-[#1d1d1f] font-display">Launch Meeting Extractor</h1>
        </div>
        <p className="text-[17px] leading-[1.47] text-[#7a7a7a] max-w-xl mt-1">
          Extract meeting decisions, tasks, deadlines, and participants in real-time. Paste a meeting URL below or drag and drop a recorded meeting audio file to process.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8 items-start">
        {/* Left Column: Form Controls */}
        <div className="lg:col-span-2 flex flex-col gap-8">
          
          <BentoCard>
            {/* Mode Tabs */}
            <div className="flex bg-[#f5f5f7] p-1 rounded-full w-full sm:w-max border border-[#e0e0e0]">
              <button
                type="button"
                onClick={() => { modeSyncLockedRef.current = false; setCurrentMode("url"); setError(null); }}
                className={`flex-1 sm:flex-none px-6 py-2 rounded-full text-[13px] font-semibold tracking-tight transition-all apple-active-scale ${
                  currentMode === "url"
                    ? "bg-white text-[#1d1d1f] border border-[#e0e0e0]"
                    : "text-[#7a7a7a] hover:text-[#1d1d1f]"
                }`}
              >
                Meeting URL
              </button>
              <button
                type="button"
                onClick={() => { modeSyncLockedRef.current = true; setCurrentMode("local"); setError(null); }}
                className={`flex-1 sm:flex-none px-6 py-2 rounded-full text-[13px] font-semibold tracking-tight transition-all apple-active-scale ${
                  currentMode === "local"
                    ? "bg-white text-[#1d1d1f] border border-[#e0e0e0]"
                    : "text-[#7a7a7a] hover:text-[#1d1d1f]"
                }`}
              >
                Local Upload
              </button>
            </div>

            <form onSubmit={handleSubmit} className="flex flex-col gap-6">
              {currentMode === "url" ? (
                <div className="flex flex-col gap-5">
                  <div className="flex flex-col gap-2">
                    <label htmlFor="meeting-url" className="text-[11px] font-semibold text-[#7a7a7a] uppercase tracking-wider">
                      Meeting URL
                    </label>
                    <input
                      id="meeting-url"
                      type="url"
                      value={meetingUrl}
                      onChange={handleUrlChange}
                      placeholder="https://meet.google.com/abc-defg-hij"
                      disabled={running}
                      className="w-full bg-white border border-[#e0e0e0] focus:border-[#0066cc] rounded-full px-5 py-3 text-[17px] text-[#1d1d1f] outline-none transition-all disabled:opacity-50 placeholder-[#7a7a7a]"
                    />
                  </div>

                  <div className="flex flex-col gap-2">
                    <span className="text-[11px] font-semibold text-[#7a7a7a] uppercase tracking-wider">
                      Platform Selector
                    </span>
                    <div className="grid grid-cols-3 gap-3">
                      <button
                        type="button"
                        disabled={running}
                        onClick={() => setSelectedPlatform("meet")}
                        className={`flex items-center justify-center gap-2 py-2.5 px-4 rounded-full border text-[14px] transition-all apple-active-scale ${
                          selectedPlatform === "meet"
                            ? "border-2 border-[#0066cc] bg-[#fafafc] text-[#1d1d1f] font-semibold"
                            : "border-[#e0e0e0] hover:border-[#7a7a7a] bg-white text-[#1d1d1f]"
                        }`}
                      >
                        <span className="w-5 h-5 rounded-full bg-green-500 flex items-center justify-center text-[10px] text-white font-bold shrink-0">M</span>
                        <span className="text-xs">Google Meet</span>
                      </button>
                      <button
                        type="button"
                        disabled={running}
                        onClick={() => setSelectedPlatform("zoom")}
                        className={`flex items-center justify-center gap-2 py-2.5 px-4 rounded-full border text-[14px] transition-all apple-active-scale ${
                          selectedPlatform === "zoom"
                            ? "border-2 border-[#0066cc] bg-[#fafafc] text-[#1d1d1f] font-semibold"
                            : "border-[#e0e0e0] hover:border-[#7a7a7a] bg-white text-[#1d1d1f]"
                        }`}
                      >
                        <span className="w-5 h-5 rounded-full bg-blue-50 flex items-center justify-center text-[10px] text-white font-bold shrink-0">Z</span>
                        <span className="text-xs">Zoom</span>
                      </button>
                      <button
                        type="button"
                        disabled={running}
                        onClick={() => setSelectedPlatform("teams")}
                        className={`flex items-center justify-center gap-2 py-2.5 px-4 rounded-full border text-[14px] transition-all apple-active-scale ${
                          selectedPlatform === "teams"
                            ? "border-2 border-[#0066cc] bg-[#fafafc] text-[#1d1d1f] font-semibold"
                            : "border-[#e0e0e0] hover:border-[#7a7a7a] bg-white text-[#1d1d1f]"
                        }`}
                      >
                        <span className="w-5 h-5 rounded-full bg-indigo-500 flex items-center justify-center text-[10px] text-white font-bold shrink-0">T</span>
                        <span className="text-xs">Teams</span>
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="flex flex-col gap-2">
                  <span className="text-[11px] font-semibold text-[#7a7a7a] uppercase tracking-wider">
                    Audio / Video File
                  </span>
                  <div
                    onDragEnter={handleDrag}
                    onDragOver={handleDrag}
                    onDragLeave={handleDrag}
                    onDrop={handleDrop}
                    onClick={() => !running && fileInputRef.current?.click()}
                    className={`border border-dashed rounded-[18px] p-8 flex flex-col items-center justify-center gap-3 cursor-pointer transition-all ${
                      dragActive ? "border-[#0066cc] bg-[#fafafc]" : "border-[#e0e0e0] hover:border-[#7a7a7a] bg-[#f5f5f7]/50"
                    } ${running ? "opacity-50 cursor-not-allowed" : ""}`}
                  >
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="audio/*,video/*"
                      onChange={handleFileChange}
                      disabled={running}
                      className="hidden"
                    />
                    <div className="w-12 h-12 rounded-full bg-white border border-[#e0e0e0] flex items-center justify-center text-[#7a7a7a]">
                      <UploadSimple size={24} />
                    </div>
                    {localFile ? (
                      <div className="text-center">
                        <span className="text-sm font-semibold text-[#1d1d1f]">{localFile.name}</span>
                        <p className="text-xs text-[#7a7a7a] mt-1">{(localFile.size / (1024 * 1024)).toFixed(2)} MB · Click to change file</p>
                      </div>
                    ) : (
                      <div className="text-center flex flex-col gap-1">
                        <span className="text-sm font-medium text-[#1d1d1f]">Drag & drop files here, or click to browse</span>
                        <p className="text-xs text-[#7a7a7a]">Supports WAV, MP3, M4A, etc.</p>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* ── Meeting Category / Purpose Selector ── */}
              <div className="flex flex-col gap-2">
                <span className="text-[11px] font-semibold text-[#7a7a7a] uppercase tracking-wider">
                  Meeting Category / Purpose
                </span>
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
                  {[
                    { id: "corporate", label: "Corporate", emoji: "🏢" },
                    { id: "preplacement", label: "Placement Drive", emoji: "🎓" },
                    { id: "academic", label: "Lecture / Webinar", emoji: "📚" },
                    { id: "client", label: "Client Pitch", emoji: "💼" },
                    { id: "auto", label: "Auto-Detect", emoji: "⚡" }
                  ].map(cat => (
                    <button
                      key={cat.id}
                      type="button"
                      disabled={running}
                      onClick={() => setMeetingType(cat.id as any)}
                      className={`flex items-center justify-center gap-1.5 py-2 px-3 rounded-full border text-[12px] font-medium transition-all apple-active-scale ${
                        meetingType === cat.id
                          ? "border-2 border-[#0066cc] bg-[#fafafc] text-[#1d1d1f] font-semibold"
                          : "border-[#e0e0e0] hover:border-[#7a7a7a] bg-white text-[#7a7a7a]"
                      }`}
                    >
                      <span className="text-xs">{cat.emoji}</span>
                      <span className="truncate">{cat.label}</span>
                    </button>
                  ))}
                </div>
              </div>

              {backendOffline && (
                <div className="flex gap-3 bg-amber-50 border border-amber-200/50 p-4 rounded-[11px] text-amber-700 text-xs items-start animate-fade-in">
                  <Warning size={18} className="shrink-0 mt-0.5" />
                  <div className="flex-1">
                    <span className="font-semibold">Backend Offline</span>
                    <span className="text-amber-600"> — The Python server (port 5000) is not responding. Please restart it with </span>
                    <code className="bg-amber-100 px-1.5 py-0.5 rounded text-[10px] font-mono">python app.py</code>
                  </div>
                </div>
              )}

              {error && (
                <div className="flex gap-3 bg-red-50 border border-red-200/50 p-4 rounded-[11px] text-[#dc2626] text-xs items-start animate-fade-in">
                  <WarningOctagon size={18} className="shrink-0 mt-0.5" />
                  <div className="flex-1 font-medium">{error}</div>
                </div>
              )}

              <button
                type="submit"
                disabled={running || (currentMode === "url" && !meetingUrl.trim()) || (currentMode === "local" && !localFile)}
                className="w-full bg-[#0066cc] hover:bg-[#0071e3] text-white rounded-full py-3 px-6 text-[17px] font-medium transition-all flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed apple-active-scale"
              >
                {running ? (
                  <>
                    <Hourglass size={18} className="animate-spin" />
                    <span>Processing Extraction...</span>
                  </>
                ) : (
                  <>
                    <span>Deploy Bot</span>
                    <ArrowRight size={16} />
                  </>
                )}
              </button>
            </form>
          </BentoCard>

          {/* ── Live Transcript Panel — shows during meeting ──────────── */}
          {(running || liveChunks.length > 0) && currentMode === "url" && (
            <div className="flex flex-col gap-3 animate-fade-in">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-[#0066cc] animate-pulse" />
                  <span className="text-[13px] font-semibold text-[#1d1d1f] uppercase tracking-wider">
                    Live Transcript
                  </span>
                  {liveChunks.length > 0 && (
                    <span className="text-[11px] text-[#7a7a7a] font-normal">
                      {liveChunks.length} chunk{liveChunks.length !== 1 ? 's' : ''} · {liveChunks.reduce((a, c) => a + (c.word_count || 0), 0)} words
                    </span>
                  )}
                </div>
                {!running && liveChunks.length > 0 && (
                  <span className="text-[11px] text-[#34c759] font-semibold">✓ Transcription complete</span>
                )}
              </div>

              <div
                id="live-transcript-panel"
                className="bg-[#f5f5f7] border border-[#e0e0e0] rounded-[18px] p-5 max-h-64 overflow-y-auto flex flex-col gap-3 text-sm"
              >
                {liveChunks.length === 0 ? (
                  <div className="flex items-center gap-2 text-[#7a7a7a]">
                    <Hourglass size={14} className="animate-spin shrink-0" />
                    <span className="text-[13px]">Waiting for first audio segment (every 3 minutes)...</span>
                  </div>
                ) : (
                  liveChunks.map((chunk) => (
                    <div key={chunk.chunk_index} className="flex flex-col gap-1 border-b border-[#e0e0e0] pb-3 last:border-b-0 last:pb-0">
                      <div className="flex items-center gap-2">
                        <CheckCircle size={12} className="text-[#34c759] shrink-0" />
                        <span className="text-[11px] font-semibold text-[#7a7a7a] font-mono">
                          {Math.floor(chunk.start_time / 60)}:{String(Math.floor(chunk.start_time % 60)).padStart(2, '0')}
                          &nbsp;–&nbsp;
                          {Math.floor(chunk.end_time / 60)}:{String(Math.floor(chunk.end_time % 60)).padStart(2, '0')}
                        </span>
                        <span className="text-[10px] text-[#b0b0b0]">{chunk.word_count} words</span>
                      </div>
                      <p className="text-[13px] leading-relaxed text-[#1d1d1f] pl-4">
                        {chunk.text || <span className="text-[#b0b0b0] italic">No speech detected</span>}
                      </p>
                    </div>
                  ))
                )}
                <div ref={liveTranscriptBottomRef} />
              </div>
            </div>
          )}

        </div>

        {/* Right Column: Timeline tracker (sticky) */}
        <div>
          <BentoCard>
            <div className="flex items-center justify-between border-b border-[#e0e0e0] pb-3">
              <div className="flex items-center gap-2">
                <List size={18} className="text-[#0066cc]" />
                <h2 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Pipeline Tracker</h2>
              </div>
              {running && (
                <span className="w-2.5 h-2.5 rounded-full bg-[#0066cc] animate-pulse" />
              )}
            </div>

            <div className="flex flex-col gap-6 relative pl-5 border-l border-[#e0e0e0] ml-2 py-2 mt-4">
              {(currentMode === "local"
                ? PIPELINE_STEPS.filter(step => !["joining", "recording", "waiting"].includes(step.id))
                : PIPELINE_STEPS
              ).map((step) => {
                const stepState = timeline[step.id];
                if (!stepState) return null;
                
                const isRunning = stepState.status === "running";
                const isDone = stepState.status === "done";
                const isError = stepState.status === "error";

                return (
                  <div key={step.id} className="relative flex flex-col gap-1 transition-all">
                    {/* Dot indicator */}
                    <div className="absolute -left-[30px] top-1 z-10 flex items-center justify-center">
                      {isDone ? (
                        <div className="w-4.5 h-4.5 rounded-full bg-[#16a34a] flex items-center justify-center text-white border-2 border-white shadow-none">
                          <CheckCircle size={10} weight="bold" />
                        </div>
                      ) : isRunning ? (
                        <div className="w-4.5 h-4.5 rounded-full bg-[#0066cc] flex items-center justify-center text-white border-2 border-white shadow-none animate-pulse">
                          <Play size={8} weight="fill" />
                        </div>
                      ) : isError ? (
                        <div className="w-4.5 h-4.5 rounded-full bg-[#dc2626] flex items-center justify-center text-white border-2 border-white shadow-none">
                          <WarningOctagon size={10} weight="bold" />
                        </div>
                      ) : (
                        <div className="w-3 h-3 rounded-full bg-[#e0e0e0] border-2 border-white" />
                      )}
                    </div>

                    <span className={`text-[12px] font-semibold tracking-tight transition-all ${
                      isRunning ? "text-[#0066cc]" : isDone ? "text-[#1d1d1f]" : isError ? "text-[#dc2626]" : "text-[#7a7a7a]"
                    }`}>
                      {stepState.title}
                    </span>
                    <p className={`text-[11px] leading-snug transition-all ${
                      isRunning ? "text-[#1d1d1f] font-medium" : isDone ? "text-[#7a7a7a]" : isError ? "text-[#dc2626]" : "text-[#7a7a7a]"
                    }`}>
                      {stepState.message}
                    </p>
                  </div>
                );
              })}
            </div>
          </BentoCard>
        </div>
      </div>

      {/* ── Active Session Results (Bento style) ──────────────── */}
      <AnimatePresence>
        {results && (
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
            className="flex flex-col gap-8 mt-4 border-t border-[#e0e0e0] pt-10"
          >
            <div className="flex items-center gap-2">
              <Sparkle size={18} className="text-[#0066cc]" weight="fill" />
              <h2 className="text-[21px] font-semibold text-[#1d1d1f] font-display">Extracted Session Insights</h2>
            </div>

            {/* Summary & Participants */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <BentoCard className="md:col-span-2">
                <div className="flex items-center gap-2.5">
                  <Bookmark size={18} className="text-[#0066cc]" />
                  <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Executive Summary</h3>
                </div>
                <p className="text-[15px] text-[#1d1d1f] leading-[1.5] whitespace-pre-wrap">
                  {results.meeting_summary || "No summary available."}
                </p>
              </BentoCard>

              <BentoCard>
                <div className="flex items-center gap-2.5">
                  <Users size={18} className="text-[#0066cc]" />
                  <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Participants</h3>
                </div>
                <div className="flex flex-wrap gap-2">
                  {results.participants && results.participants.length > 0 ? (
                    results.participants.map((person, idx) => (
                      <span key={idx} className="bg-[#f5f5f7] text-[#1d1d1f] text-[13px] px-3.5 py-1.5 rounded-full border border-[#e0e0e0] font-medium">
                        {person}
                      </span>
                    ))
                  ) : (
                    <p className="text-xs text-[#7a7a7a]">No participants listed.</p>
                  )}
                </div>
              </BentoCard>
            </div>

            {/* === CORPORATE SECTIONS === */}
            {(results.action_items || results.deadlines || results.decisions || results.key_topics || results.follow_ups || results.risks_mentioned) && (
              <div className="flex flex-col gap-6">
                {/* Action Items & Deadlines Bento Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Action Items */}
              <BentoCard>
                <div className="flex justify-between items-center border-b border-[#e0e0e0] pb-3">
                  <div className="flex items-center gap-2.5">
                    <CheckSquare size={18} className="text-[#0066cc]" />
                    <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Action Items</h3>
                  </div>
                  <span className="bg-[#f5f5f7] border border-[#e0e0e0] text-[#1d1d1f] text-xs px-2.5 py-0.5 rounded-full font-bold">
                    {results.action_items?.length || 0}
                  </span>
                </div>
                <div className="flex flex-col gap-4 max-h-[350px] overflow-y-auto pr-2">
                  {results.action_items && results.action_items.length > 0 ? (
                    results.action_items.map((item, idx) => {
                      const priority = (item.priority || "medium").toLowerCase();
                      const priorityColors = 
                        priority === "high" 
                          ? "bg-[#dc2626]/5 text-[#dc2626] border-[#dc2626]/20" 
                          : priority === "low" 
                            ? "bg-[#16a34a]/5 text-[#16a34a] border-[#16a34a]/20" 
                            : "bg-[#0066cc]/5 text-[#0066cc] border-[#0066cc]/20";
                            
                      return (
                        <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] flex gap-3 items-start bg-[#fafafc]">
                          <input type="checkbox" className="mt-1 accent-[#0066cc]" readOnly checked={item.status === "completed"} />
                          <div className="flex flex-col gap-1">
                            <span className="text-[13px] font-semibold text-[#1d1d1f] leading-snug">{item.task}</span>
                            <div className="flex flex-wrap gap-2 items-center text-[10px] text-[#7a7a7a] mt-1 font-medium">
                              <span className="bg-white text-[#1d1d1f] px-2 py-0.5 rounded border border-[#e0e0e0]">👤 {item.assigned_to}</span>
                              <span className="bg-white text-[#1d1d1f] px-2 py-0.5 rounded border border-[#e0e0e0]">📅 Due: {item.due_date}</span>
                              <span className={`px-2 py-0.5 rounded border ${priorityColors} uppercase text-[9px] font-bold`}>{priority}</span>
                            </div>
                          </div>
                        </div>
                      );
                    })
                  ) : (
                    <p className="text-xs text-[#7a7a7a]">No action items found.</p>
                  )}
                </div>
              </BentoCard>

              {/* Deadlines */}
              <BentoCard>
                <div className="flex justify-between items-center border-b border-[#e0e0e0] pb-3">
                  <div className="flex items-center gap-2.5">
                    <CalendarBlank size={18} className="text-[#0066cc]" />
                    <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Deadlines</h3>
                  </div>
                  <span className="bg-[#f5f5f7] border border-[#e0e0e0] text-[#1d1d1f] text-xs px-2.5 py-0.5 rounded-full font-bold">
                    {results.deadlines?.length || 0}
                  </span>
                </div>
                <div className="flex flex-col gap-4 max-h-[350px] overflow-y-auto pr-2">
                  {results.deadlines && results.deadlines.length > 0 ? (
                    results.deadlines.map((item, idx) => {
                      const priority = (item.priority || "medium").toLowerCase();
                      const priorityColors = 
                        priority === "high" 
                          ? "bg-[#dc2626]/5 text-[#dc2626] border-[#dc2626]/20" 
                          : priority === "low" 
                            ? "bg-[#16a34a]/5 text-[#16a34a] border-[#16a34a]/20" 
                            : "bg-[#0066cc]/5 text-[#0066cc] border-[#0066cc]/20";

                      return (
                        <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] flex justify-between items-start bg-[#fafafc]">
                          <div className="flex flex-col gap-1.5">
                            <span className="text-[13px] font-semibold text-[#1d1d1f] leading-snug">{item.task}</span>
                            <div className="flex flex-wrap gap-2 items-center text-[10px] text-[#7a7a7a] font-medium">
                              <span className="bg-white text-[#1d1d1f] px-2 py-0.5 rounded border border-[#e0e0e0]">👤 Assigned: {item.assigned_to}</span>
                              <span className={`px-2 py-0.5 rounded border ${priorityColors} uppercase text-[9px] font-bold`}>{priority}</span>
                            </div>
                          </div>
                          <div className="text-right flex flex-col gap-0.5 shrink-0 ml-2">
                            <span className="text-[10px] font-semibold text-[#7a7a7a] uppercase tracking-wider">Date</span>
                            <span className="text-xs font-bold text-[#0066cc]">{item.date}</span>
                          </div>
                        </div>
                      );
                    })
                  ) : (
                    <p className="text-xs text-[#7a7a7a]">No deadlines found.</p>
                  )}
                </div>
              </BentoCard>
            </div>

            {/* Decisions & Key Topics */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Decisions Card */}
              <BentoCard>
                <div className="flex justify-between items-center border-b border-[#e0e0e0] pb-3">
                  <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Decisions Made</h3>
                  <span className="bg-[#f5f5f7] border border-[#e0e0e0] text-[#1d1d1f] text-xs px-2.5 py-0.5 rounded-full font-bold">
                    {results.decisions?.length || 0}
                  </span>
                </div>
                <div className="flex flex-col gap-3 max-h-[300px] overflow-y-auto pr-2">
                  {results.decisions && results.decisions.length > 0 ? (
                    results.decisions.map((item, idx) => {
                      if (typeof item === "string") {
                        return (
                          <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] bg-[#fafafc]">
                            <span className="text-[13px] font-medium text-[#1d1d1f]">{item}</span>
                          </div>
                        );
                      }
                      return (
                        <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] bg-[#fafafc] flex flex-col gap-1">
                          <span className="text-[13px] font-semibold text-[#1d1d1f] leading-snug">{item.decision}</span>
                          <div className="flex flex-wrap gap-2 text-[10px] text-[#7a7a7a] mt-1 font-medium">
                            <span className="bg-white text-[#1d1d1f] px-2 py-0.5 rounded border border-[#e0e0e0]">👤 By: {item.made_by}</span>
                            {item.impact && <span className="bg-white text-[#1d1d1f] px-2 py-0.5 rounded border border-[#e0e0e0]">🎯 Impact: {item.impact}</span>}
                          </div>
                        </div>
                      );
                    })
                  ) : (
                    <p className="text-xs text-[#7a7a7a]">No decisions recorded.</p>
                  )}
                </div>
              </BentoCard>

              {/* Key Topics Card */}
              <BentoCard>
                <div className="flex justify-between items-center border-b border-[#e0e0e0] pb-3">
                  <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Key Topics Discussed</h3>
                  <span className="bg-[#f5f5f7] border border-[#e0e0e0] text-[#1d1d1f] text-xs px-2.5 py-0.5 rounded-full font-bold">
                    {results.key_topics?.length || 0}
                  </span>
                </div>
                <div className="flex flex-col gap-3 max-h-[300px] overflow-y-auto pr-2">
                  {results.key_topics && results.key_topics.length > 0 ? (
                    results.key_topics.map((item, idx) => {
                      if (typeof item === "string") {
                        return (
                          <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] bg-[#fafafc]">
                            <span className="text-[13px] font-medium text-[#1d1d1f]">{item}</span>
                          </div>
                        );
                      }
                      return (
                        <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] bg-[#fafafc] flex flex-col gap-1.5">
                          <span className="text-[13px] font-semibold text-[#1d1d1f]">{item.topic}</span>
                          {item.summary && <p className="text-[13px] text-[#7a7a7a] leading-relaxed">{item.summary}</p>}
                        </div>
                      );
                    })
                  ) : (
                    <p className="text-xs text-[#7a7a7a]">No key topics extracted.</p>
                  )}
                </div>
              </BentoCard>
            </div>

            {/* Risks & Follow-ups */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Risks Card (Caution styled) */}
              <div className="bg-white border border-[#e0e0e0] rounded-[18px] p-6 md:p-8 flex flex-col gap-4 shadow-none">
                <div className="flex items-center gap-2.5 text-[#d97706] border-b border-[#e0e0e0] pb-3">
                  <Warning size={18} weight="fill" />
                  <h3 className="text-[17px] font-semibold uppercase tracking-wider font-display">Risks Mentioned</h3>
                </div>
                <div className="flex flex-col gap-3 max-h-[250px] overflow-y-auto pr-2">
                  {results.risks_mentioned && results.risks_mentioned.length > 0 ? (
                    results.risks_mentioned.map((item, idx) => {
                      if (typeof item === "string") {
                        return (
                          <div key={idx} className="bg-[#fafafc] border border-[#e0e0e0] p-3.5 rounded-[11px]">
                            <span className="text-[13px] font-medium text-[#1d1d1f]">{item}</span>
                          </div>
                        );
                      }
                      return (
                        <div key={idx} className="bg-[#fafafc] border border-[#e0e0e0] p-3.5 rounded-[11px] flex flex-col gap-1">
                          <span className="text-[13px] font-semibold text-[#1d1d1f] leading-snug">{item.risk}</span>
                          <span className="text-[10px] text-[#7a7a7a] font-medium mt-1">👤 Raised by: {item.raised_by}</span>
                        </div>
                      );
                    })
                  ) : (
                    <p className="text-xs text-[#7a7a7a] font-medium">No risks were flagged in the discussion.</p>
                  )}
                </div>
              </div>

              {/* Follow-ups Card */}
              <BentoCard>
                <div className="flex justify-between items-center border-b border-[#e0e0e0] pb-3">
                  <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Follow-ups</h3>
                  <span className="bg-[#f5f5f7] border border-[#e0e0e0] text-[#1d1d1f] text-xs px-2.5 py-0.5 rounded-full font-bold">
                    {results.follow_ups?.length || 0}
                  </span>
                </div>
                <div className="flex flex-col gap-3 max-h-[250px] overflow-y-auto pr-2">
                  {results.follow_ups && results.follow_ups.length > 0 ? (
                    results.follow_ups.map((item, idx) => {
                      if (typeof item === "string") {
                        return (
                          <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] bg-[#fafafc]">
                            <span className="text-[13px] font-medium text-[#1d1d1f]">{item}</span>
                          </div>
                        );
                      }
                      const topic = item.topic || item.item || "Follow up";
                      const owner = item.owner || item.responsible || "Unknown";
                      const date = item.suggested_date || "Not specified";
                      return (
                        <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] bg-[#fafafc] flex flex-col gap-1">
                          <span className="text-[13px] font-semibold text-[#1d1d1f] leading-snug">{topic}</span>
                          <div className="flex flex-wrap gap-2 text-[10px] text-[#7a7a7a] mt-1 font-medium">
                            <span className="bg-white text-[#1d1d1f] px-2 py-0.5 rounded border border-[#e0e0e0]">👤 Owner: {owner}</span>
                            <span className="bg-white text-[#1d1d1f] px-2 py-0.5 rounded border border-[#e0e0e0]">📅 Target: {date}</span>
                          </div>
                        </div>
                      );
                    })
                  ) : (
                    <p className="text-xs text-[#7a7a7a]">No follow-ups recorded.</p>
                  )}
                </div>
              </BentoCard>
            </div>

            </div>
            )}

            {/* === PREPLACEMENT SECTIONS === */}
            {(results.job_roles || results.ctc_breakdown || results.selection_process) && (
              <div className="flex flex-col gap-6">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <BentoCard>
                    <div className="flex justify-between items-center border-b border-[#e0e0e0] pb-3">
                      <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Job Roles</h3>
                      <span className="bg-[#f5f5f7] border border-[#e0e0e0] text-[#1d1d1f] text-xs px-2.5 py-0.5 rounded-full font-bold">
                        {results.job_roles?.length || 0}
                      </span>
                    </div>
                    <div className="flex flex-col gap-3 max-h-[350px] overflow-y-auto pr-2 mt-2">
                      {results.job_roles?.map((role, idx) => (
                        <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] bg-[#fafafc] flex flex-col gap-1">
                          <span className="text-[13px] font-semibold text-[#1d1d1f]">{role.role}</span>
                          <div className="flex flex-wrap gap-2 text-[10px] text-[#7a7a7a] mt-1 font-medium">
                            {role.location && <span className="bg-white text-[#1d1d1f] px-2 py-0.5 rounded border border-[#e0e0e0]">📍 {role.location}</span>}
                            {role.cgpa_cutoff && <span className="bg-white text-[#1d1d1f] px-2 py-0.5 rounded border border-[#e0e0e0]">🎓 CGPA: {role.cgpa_cutoff}</span>}
                          </div>
                        </div>
                      ))}
                    </div>
                  </BentoCard>
                  
                  <BentoCard>
                    <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display border-b border-[#e0e0e0] pb-3">CTC Breakdown</h3>
                    {results.ctc_breakdown ? (
                      <div className="flex flex-col gap-3 mt-2 text-[13px] text-[#1d1d1f]">
                        <div className="flex justify-between border-b border-[#e0e0e0] pb-2"><span className="text-[#7a7a7a]">Total CTC</span><span className="font-semibold">{results.ctc_breakdown.total_ctc}</span></div>
                        <div className="flex justify-between border-b border-[#e0e0e0] pb-2"><span className="text-[#7a7a7a]">Base Salary</span><span className="font-semibold">{results.ctc_breakdown.base_salary}</span></div>
                        {results.ctc_breakdown.stipend && <div className="flex justify-between border-b border-[#e0e0e0] pb-2"><span className="text-[#7a7a7a]">Stipend</span><span className="font-semibold">{results.ctc_breakdown.stipend}</span></div>}
                      </div>
                    ) : <p className="text-xs text-[#7a7a7a]">No CTC information available.</p>}
                  </BentoCard>
                </div>
              </div>
            )}

            {/* === ACADEMIC SECTIONS === */}
            {(results.core_concepts || results.exam_dates || results.assignment_deadlines) && (
              <div className="flex flex-col gap-6">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <BentoCard>
                    <div className="flex justify-between items-center border-b border-[#e0e0e0] pb-3">
                      <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Core Concepts</h3>
                      <span className="bg-[#f5f5f7] border border-[#e0e0e0] text-[#1d1d1f] text-xs px-2.5 py-0.5 rounded-full font-bold">
                        {results.core_concepts?.length || 0}
                      </span>
                    </div>
                    <div className="flex flex-col gap-3 max-h-[350px] overflow-y-auto pr-2 mt-2">
                      {results.core_concepts?.map((concept, idx) => (
                        <div key={idx} className="border border-[#e0e0e0] p-4 rounded-[11px] bg-[#fafafc] flex flex-col gap-1.5">
                          <span className="text-[13px] font-semibold text-[#1d1d1f]">{concept.concept}</span>
                          <p className="text-[13px] text-[#7a7a7a] leading-relaxed">{concept.explanation}</p>
                        </div>
                      ))}
                    </div>
                  </BentoCard>
                  
                  <BentoCard>
                    <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display border-b border-[#e0e0e0] pb-3">Exams & Assignments</h3>
                    <div className="flex flex-col gap-3 mt-2 max-h-[350px] overflow-y-auto pr-2">
                      {results.exam_dates?.map((exam, idx) => (
                        <div key={idx} className="border border-[#e0e0e0] p-3 rounded-[11px] bg-[#fafafc] flex justify-between items-center">
                          <span className="text-[13px] font-semibold text-[#1d1d1f]">📝 {exam.exam_name}</span>
                          <span className="text-xs font-bold text-[#0066cc]">{exam.date}</span>
                        </div>
                      ))}
                      {results.assignment_deadlines?.map((assignment, idx) => (
                        <div key={idx} className="border border-[#e0e0e0] p-3 rounded-[11px] bg-[#fafafc] flex justify-between items-center">
                          <span className="text-[13px] font-medium text-[#1d1d1f]">📋 {assignment.task}</span>
                          <span className="text-xs font-bold text-[#0066cc]">{assignment.date}</span>
                        </div>
                      ))}
                    </div>
                  </BentoCard>
                </div>
              </div>
            )}

            {/* === CLIENT SECTIONS === */}
            {(results.client_requirements || results.pricing_discussed || results.agreed_next_steps) && (
              <div className="flex flex-col gap-6">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <BentoCard>
                    <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display border-b border-[#e0e0e0] pb-3">Client Requirements</h3>
                    <ul className="list-disc pl-5 mt-2 text-[13px] text-[#1d1d1f] flex flex-col gap-2 max-h-[350px] overflow-y-auto pr-2">
                      {results.client_requirements?.map((req, idx) => (
                        <li key={idx}>{req}</li>
                      ))}
                    </ul>
                  </BentoCard>
                  
                  <BentoCard>
                    <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display border-b border-[#e0e0e0] pb-3">Pricing & Next Steps</h3>
                    <div className="flex flex-col max-h-[350px] overflow-y-auto pr-2 mt-2">
                      {results.pricing_discussed && (
                        <div className="border border-[#e0e0e0] p-4 rounded-[11px] bg-[#fafafc] mb-4">
                          <span className="block text-[13px] font-semibold text-[#1d1d1f] mb-1">Pricing: {results.pricing_discussed.pricing_model}</span>
                          <span className="block text-[13px] text-[#7a7a7a]">Budget: {results.pricing_discussed.budget_mentioned}</span>
                        </div>
                      )}
                      <div className="flex flex-col gap-3">
                        {results.agreed_next_steps?.map((step, idx) => (
                          <div key={idx} className="border border-[#e0e0e0] p-3 rounded-[11px] flex justify-between items-center bg-[#fafafc]">
                            <span className="text-[13px] font-medium text-[#1d1d1f]">{step.task}</span>
                            <span className="text-xs font-bold text-[#0066cc]">{step.date}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  </BentoCard>
                </div>
              </div>
            )}

            {/* Collapsible Transcript Container */}
            <div className="bg-white border border-[#e0e0e0] rounded-[18px] overflow-hidden">
              <button
                type="button"
                onClick={() => setIsTranscriptOpen(!isTranscriptOpen)}
                className="w-full flex items-center justify-between p-6 hover:bg-[#fafafc] transition-all outline-none"
              >
                <div className="flex items-center gap-3">
                  <List size={18} className="text-[#0066cc]" />
                  <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Meeting Transcript</h3>
                </div>
                <div className="flex items-center gap-2 text-[#7a7a7a]">
                  <span className="text-[13px] font-medium">{isTranscriptOpen ? "Collapse" : "Expand"}</span>
                  {isTranscriptOpen ? <CaretDown size={16} /> : <CaretRight size={16} />}
                </div>
              </button>

              <AnimatePresence>
                {isTranscriptOpen && (
                  <motion.div
                    initial={{ height: 0 }}
                    animate={{ height: "auto" }}
                    exit={{ height: 0 }}
                    transition={{ duration: 0.3, ease: "easeInOut" }}
                    className="overflow-hidden border-t border-[#e0e0e0]"
                  >
                    <div className="p-6 bg-[#fafafc]">
                      <div className="max-h-96 overflow-y-auto bg-white border border-[#e0e0e0] rounded-[11px] p-5 font-mono text-[13px] leading-relaxed text-[#1d1d1f] whitespace-pre-wrap">
                        {results.transcript || "No transcript available."}
                      </div>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            {/* Downloads & Calendar Sync Status */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              {/* Download PDF & Word */}
              <BentoCard className="md:col-span-2">
                <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Available Downloads</h3>
                <p className="text-[13px] text-[#7a7a7a] leading-relaxed">
                  Download full meeting reports formatted in either PDF or Word Document formats.
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 mt-2">
                  <a
                    href="/download/pdf"
                    className="flex items-center gap-4 p-4 border border-[#e0e0e0] rounded-[18px] hover:border-[#0066cc] hover:bg-[#fafafc] active:scale-[0.98] transition-all group outline-none apple-active-scale"
                  >
                    <div className="w-10 h-10 rounded-[11px] bg-red-50 text-red-600 flex items-center justify-center shrink-0">
                      <FilePdf size={22} weight="fill" />
                    </div>
                    <div>
                      <span className="block text-[14px] font-semibold text-[#1d1d1f]">Download PDF Report</span>
                      <span className="block text-[11px] text-[#7a7a7a] mt-0.5">Polished executive report</span>
                    </div>
                  </a>

                  <a
                    href="/download/docx"
                    className="flex items-center gap-4 p-4 border border-[#e0e0e0] rounded-[18px] hover:border-[#0066cc] hover:bg-[#fafafc] active:scale-[0.98] transition-all group outline-none apple-active-scale"
                  >
                    <div className="w-10 h-10 rounded-[11px] bg-blue-50 text-[#0066cc] flex items-center justify-center shrink-0">
                      <FileDoc size={22} weight="fill" />
                    </div>
                    <div>
                      <span className="block text-[14px] font-semibold text-[#1d1d1f]">Download Word Report</span>
                      <span className="block text-[11px] text-[#7a7a7a] mt-0.5">Editable meeting notes</span>
                    </div>
                  </a>
                </div>
              </BentoCard>

              {/* Calendar Sync Panel */}
              <BentoCard>
                <div className="flex items-center gap-2.5">
                  <CalendarBlank size={18} className="text-[#0066cc]" />
                  <h3 className="text-[17px] font-semibold text-[#1d1d1f] font-display">Google Calendar Sync</h3>
                </div>
                
                {calendarSyncDetails ? (
                  <div className="flex flex-col gap-3">
                    <span className="text-[13px] font-semibold text-[#1d1d1f] leading-snug">{calendarSyncDetails.message || "Synced successfully."}</span>
                    
                    {calendarSyncDetails.deadlines_added && calendarSyncDetails.deadlines_added.length > 0 && (
                      <div className="flex flex-col gap-1 mt-1">
                        <span className="text-[10px] font-bold text-[#7a7a7a] uppercase tracking-wider">Synced Deadlines</span>
                        <ul className="text-[13px] text-[#7a7a7a] list-disc pl-4 flex flex-col gap-0.5 font-medium">
                          {calendarSyncDetails.deadlines_added.map((d, i) => (
                            <li key={i}>{d}</li>
                          ))}
                        </ul>
                      </div>
                    )}

                    {calendarSyncDetails.actions_added && calendarSyncDetails.actions_added.length > 0 && (
                      <div className="flex flex-col gap-1 mt-1">
                        <span className="text-[10px] font-bold text-[#7a7a7a] uppercase tracking-wider">Synced Actions</span>
                        <ul className="text-[13px] text-[#7a7a7a] list-disc pl-4 flex flex-col gap-0.5 font-medium">
                          {calendarSyncDetails.actions_added.map((a, i) => (
                            <li key={i}>{a}</li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                ) : (
                  <p className="text-[13px] text-[#7a7a7a] leading-relaxed">
                    Sync status will update once calendar sync finishes at the end of the extraction pipeline.
                  </p>
                )}
              </BentoCard>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

