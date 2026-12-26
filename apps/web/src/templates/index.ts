export * from "./types.ts";
export * from "./catalog.ts";
export * from "./model.ts";
export * from "./validate.ts";
export * from "./client.ts";
export * from "./controller.ts";
export * from "./TemplateDesigner.tsx";
export {
  JsonDraftEditor, MethodFieldsEditor, TemplateSidebar, MethodSidebar, EvaluationSidebar, PresetSidebar,
} from "./editors.tsx";

// R6 09B additive exports (05B exports above unchanged).
export {ExperienceAdvisorPanel} from "./ExperienceAdvisorPanel.tsx";
export type {ExperienceAdvisorPanelProps} from "./ExperienceAdvisorPanel.tsx";
export {createExperienceAdvisorHttpClient, ExperienceAdvisorHttpError} from "./experienceAdvisorClient.ts";
export type {
  ExperienceAdvisorClient, SearchQuery, AdviceRequestInput, RejectRequestInput, ExtractRequestInput,
} from "./experienceAdvisorClient.ts";
export * from "./experienceAdvisorModel.ts";
export {
  ADVICE_STATES, CHAT_FORBIDDEN_KEYS, ExperienceAdvisorParseError, findForbiddenChatKey,
  parseAdvice, parseAdviceEnvelope, parseExtractResult, parseRejectResult, parseSearchResult,
} from "./experienceAdvisorTypes.ts";
export type {
  Advice, AdviceState, AdviceEnvelope, ChatInfo, ExtractResult, RejectResult, SearchResult, FactSearchItem,
  Suggestion, Hypothesis, EvidenceRef, FiltersInput,
} from "./experienceAdvisorTypes.ts";
