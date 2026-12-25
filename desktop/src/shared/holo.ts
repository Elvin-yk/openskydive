import { t } from "./i18n.ts";
import { useEffect, useState } from "react";

type Worker = {
  state: "disabled" | "unloaded" | "loading" | "ready" | "busy" | "unloading" | "failed";
  precision?: "nf4" | "bf16";
  completed?: number;
  points?: number;
  recovery_attempted?: boolean;
  last_failure?: {
    reason: string; stage: string; exit_code?: number | null; os_error?: number | null;
    dependency?: string; python?: string;
  } | null;
  stage?: string;
  reason?: string;
  active: boolean;
  connection_revision: number;
  allocated_mib?: number;
  reserved_mib?: number;
  total_mib?: number;
  load_ms?: number;
  last_ms?: number;
};

export const holoLabels = {
  disabled: t("Not set up"), unloaded: t("Not loaded"), loading: t("Loading"), ready: t("Ready"),
  busy: t("Targeting"), unloading: t("Freeing GPU memory"), failed: t("Unavailable"),
};
export const holoStages: Record<string, string> = {
  restarting: t("The process quit unexpectedly and is restarting once"), ready: t("Loaded and waiting"), inference: t("Targeting inference"),
  starting: t("Starting a separate process"), libraries: t("Preparing the inference environment"), torch: t("Importing PyTorch"),
  transformers: t("Importing Transformers and the image processor"), qwen: t("Importing the Qwen3.5 model"),
  cuda: t("Checking CUDA and BF16 support"), processor: t("Reading the image processor"), quantization: t("Setting up NF4 quantization"),
  weights: t("Loading model weights"), finalizing: t("Checking the GPU and initializing"),
};
export const holoReasons: Record<string, string> = {
  idle: t("Released after being idle. It loads in the background the next time it's needed."),
  on_demand: t("Loads in the background the first time it's needed. You can also load it early."),
  manual: t("Automatic loading is paused. Choose Load to use it again."),
  cuda: t("Needs a CUDA GPU with BF16 support."), checkpoint: t("Check the model folder, weights and quantization options."),
  dependencies: t("A dependency failed to import. Check its version in the Python environment the desktop client uses."),
  missing_dependency: t("A dependency is missing. Check the Python interpreter the desktop client uses and its installed packages."),
  out_of_memory: t("Not enough GPU memory. Free some or choose NF4, then try again."),
  system_memory: t("Not enough system or virtual memory. Free some memory, then load again."),
  dll: t("A runtime library failed to load. Check PyTorch, CUDA and bitsandbytes in the client's Python environment."),
  permission: t("Access was denied when starting the process or reading the model. Check permissions for Python and the model folder."),
  nf4_options: t("NF4 needs merged weights. Turn off the separate adapter, embedding offload and prefill graph."),
  spawn: t("Couldn't start the child process. Check the client's Python environment."),
  protocol: t("The targeting process returned an invalid result, which was discarded."),
  timeout: t("The targeting process timed out and was stopped."), process: t("The targeting process exited."), model: t("The model failed to load or run."),
};

export function useHoloWorker(http: string | undefined, paused = false, token = "") {
  const [worker, setWorker] = useState<Worker | null>(null);
  useEffect(() => {
    if (!http) {
      setWorker(null);
      return;
    }
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      if (!document.hidden) {
        try {
          const response = await fetch(http + "/api/holo", {
            signal: controller.signal,
            cache: "no-store",
            headers: token ? { Authorization: `Bearer ${token}` } : undefined,
          });
          if (!response.ok) throw new Error();
          const data = await response.json() as Worker;
          if (!controller.signal.aborted) setWorker(data);
        } catch {
          if (!controller.signal.aborted) setWorker(null);
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 1500);
    }
    if (!paused) void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [http, paused, token]);
  return [worker, setWorker] as const;
}

export function holoSummary(worker: Worker) {
  if (worker.state === "loading") return worker.stage === "restarting" || worker.recovery_attempted ? t("Restarting") : t("Loading");
  if (worker.state === "ready" && worker.completed) return t("Targeted {completed} times", { completed: worker.completed });
  return holoLabels[worker.state];
}

export function holoFailure(worker: Worker) {
  const problem = worker.last_failure;
  if (!problem) return holoReasons[worker.reason || ""];
  const parts = [
    holoStages[problem.stage],
    problem.python && "Python " + problem.python,
    problem.dependency,
    problem.os_error != null && t("system error {os_error}", { os_error: problem.os_error }),
    problem.exit_code != null && t("exit code {exit_code}", { exit_code: problem.exit_code }),
  ].filter(Boolean);
  const advice = problem.reason === "dependencies" && problem.stage === "qwen"
    ? t("Check that Transformers supports Qwen3_5ForConditionalGeneration and that related dependencies are compatible.")
    : holoReasons[problem.reason];
  const detail = parts.join(" · ");
  return detail && advice ? t("{detail}. {advice}", { detail, advice }) : detail || advice || "";
}
