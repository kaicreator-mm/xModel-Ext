/**
 * Public entry for the shared confirmed-acquisition module; imported by the
 * model and dataset import pages without touching shared shell files.
 */
export * from "./types.ts";
export {
  AssetAcquisitionParseError,
  lenientStringList,
  parseRemoteStatus,
  parseAcquisitionOptions,
  parsePreviewFiles,
  parseAssetAcquisition,
  parseAssetAcquisitionList,
} from "./parse.ts";
export {
  ACQUIRE_LIST_LIMIT,
  AssetAcquisitionError,
  buildAcquireBody,
  newAcquireRequestKey,
  createAssetAcquisitionClient,
} from "./client.ts";
export type {AssetAcquisitionClient} from "./client.ts";
export {
  AcquisitionTag,
  RemoteStatusView,
  PreviewGuidance,
  InlineAcquisitionNote,
  AcquisitionStateBlock,
  AcquireSection,
  AcquisitionRecordsCard,
  useAcquisitionTracking,
  defaultAcquisitionClient,
} from "./AcquirePanel.tsx";
export type {AcquireSectionProps, UseAcquisitionTrackingParams, AcquisitionTracking} from "./AcquirePanel.tsx";
