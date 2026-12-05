import type { BatchInferenceSummary } from "~/types/tensorzero";
import {
  BasicInfoLayout,
  BasicInfoItem,
  BasicInfoItemTitle,
  BasicInfoItemContent,
} from "~/components/layout/BasicInfoLayout";
import Chip from "~/components/ui/Chip";
import { Calendar } from "~/components/icons/Icons";
import { useFunctionConfig } from "~/context/config";
import { toFunctionUrl, toVariantUrl, toEvaluationRunsUrl } from "~/utils/urls";
import { formatDateWithSeconds } from "~/utils/date";
import { TimestampTooltip } from "~/components/ui/TimestampTooltip";
import { getFunctionTypeIcon } from "~/utils/icon";
import { formatRequestCounts } from "../BatchInferencesTable";

interface BasicInfoProps {
  batchInference: BatchInferenceSummary;
}

function TimestampChip({ timestamp }: { timestamp: string }) {
  return (
    <Chip
      icon={<Calendar className="text-fg-tertiary" />}
      label={formatDateWithSeconds(new Date(timestamp))}
      tooltip={<TimestampTooltip timestamp={timestamp} />}
    />
  );
}

export function BasicInfo({ batchInference }: BasicInfoProps) {
  const functionConfig = useFunctionConfig(batchInference.function_name);
  const functionIconConfig = getFunctionTypeIcon(functionConfig?.type ?? "");
  const { provider_status } = batchInference;
  const requestCounts = formatRequestCounts(provider_status.request_counts);

  return (
    <BasicInfoLayout>
      <BasicInfoItem>
        <BasicInfoItemTitle>Function</BasicInfoItemTitle>
        <BasicInfoItemContent>
          <Chip
            icon={functionIconConfig.icon}
            iconBg={functionIconConfig.iconBg}
            label={batchInference.function_name}
            link={toFunctionUrl(batchInference.function_name)}
            font="mono"
          />
        </BasicInfoItemContent>
      </BasicInfoItem>

      <BasicInfoItem>
        <BasicInfoItemTitle>Variant</BasicInfoItemTitle>
        <BasicInfoItemContent>
          <Chip
            label={batchInference.variant_name}
            link={toVariantUrl(
              batchInference.function_name,
              batchInference.variant_name,
            )}
            font="mono"
          />
        </BasicInfoItemContent>
      </BasicInfoItem>

      <BasicInfoItem>
        <BasicInfoItemTitle>Model</BasicInfoItemTitle>
        <BasicInfoItemContent>
          <Chip
            label={batchInference.model_name}
            secondaryLabel={`· ${batchInference.model_provider_name}`}
            font="mono"
          />
        </BasicInfoItemContent>
      </BasicInfoItem>

      {batchInference.evaluation_run_id && (
        <BasicInfoItem>
          <BasicInfoItemTitle>Evaluation Run</BasicInfoItemTitle>
          <BasicInfoItemContent>
            <Chip
              label={batchInference.evaluation_run_id}
              link={toEvaluationRunsUrl(batchInference.evaluation_run_id)}
              font="mono"
            />
          </BasicInfoItemContent>
        </BasicInfoItem>
      )}

      <BasicInfoItem>
        <BasicInfoItemTitle>Inferences</BasicInfoItemTitle>
        <BasicInfoItemContent>
          <Chip
            label={`${batchInference.inference_count} inferences`}
            tooltip="Inferences in the batch"
          />
          {requestCounts !== undefined && (
            <Chip
              label={requestCounts}
              tooltip="Request counts reported by the provider"
            />
          )}
        </BasicInfoItemContent>
      </BasicInfoItem>

      {provider_status.provider_state !== undefined && (
        <BasicInfoItem>
          <BasicInfoItemTitle>Provider State</BasicInfoItemTitle>
          <BasicInfoItemContent>
            <Chip label={provider_status.provider_state} font="mono" />
          </BasicInfoItemContent>
        </BasicInfoItem>
      )}

      {provider_status.failure_reason !== undefined && (
        <BasicInfoItem>
          <BasicInfoItemTitle>Failure Reason</BasicInfoItemTitle>
          <BasicInfoItemContent wrap>
            <span className="text-sm md:px-2">
              {provider_status.failure_reason}
            </span>
          </BasicInfoItemContent>
        </BasicInfoItem>
      )}

      <BasicInfoItem>
        <BasicInfoItemTitle>Created</BasicInfoItemTitle>
        <BasicInfoItemContent>
          <TimestampChip timestamp={batchInference.created_at} />
        </BasicInfoItemContent>
      </BasicInfoItem>

      <BasicInfoItem>
        <BasicInfoItemTitle>Last Polled</BasicInfoItemTitle>
        <BasicInfoItemContent>
          <TimestampChip timestamp={batchInference.last_updated_at} />
          <Chip
            label={`${batchInference.poll_count} polls`}
            tooltip="Status rows written after the batch was started"
          />
        </BasicInfoItemContent>
      </BasicInfoItem>

      {provider_status.ended_at !== undefined && (
        <BasicInfoItem>
          <BasicInfoItemTitle>Provider Ended</BasicInfoItemTitle>
          <BasicInfoItemContent>
            <TimestampChip timestamp={provider_status.ended_at} />
          </BasicInfoItemContent>
        </BasicInfoItem>
      )}
    </BasicInfoLayout>
  );
}
