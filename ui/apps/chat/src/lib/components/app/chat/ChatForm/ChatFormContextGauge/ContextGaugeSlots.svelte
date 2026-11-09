<script lang="ts">
	import { ChatService } from '#lib/services/index.ts';
	import type { ApiSlotContext } from '#lib/types/api.js';
	import { formatParameters } from '#lib/utils/formatters.ts';

	interface Props {
		model: string | null;
	}

	let { model }: Props = $props();
	let slots = $state<ApiSlotContext[] | null>(null);
	let unavailable = $state(false);
	const refreshIntervalMs = 3000;

	$effect(() => {
		const modelId = model;
		const controller = new AbortController();

		let timer: ReturnType<typeof setTimeout> | undefined;

		slots = null;
		unavailable = false;

		async function refresh() {
			try {
				const result = await ChatService.getSlots(modelId, controller.signal);

				if (controller.signal.aborted) return;

				slots = result;
				unavailable = false;
			} catch {
				if (controller.signal.aborted) return;

				slots = null;
				unavailable = true;
			}

			timer = setTimeout(refresh, refreshIntervalMs);
		}

		void refresh();

		return () => {
			controller.abort();
			clearTimeout(timer);
		};
	});
</script>

<div class="mt-3 border-t border-border/50 pt-4 text-xs max-md:text-[13px]">
	<p class="text-muted-foreground">Server slots</p>

	{#if unavailable}
		<p class="mt-2 text-muted-foreground">Slot usage is unavailable.</p>
	{:else if slots === null}
		<p class="mt-2 text-muted-foreground">Loading slots...</p>
	{:else if slots.length === 0}
		<p class="mt-2 text-muted-foreground">No slots reported.</p>
	{:else}
		<div class="mt-2 flex flex-col gap-2">
			{#each slots as slot (slot.id)}
				<div class="flex items-center justify-between gap-2">
					<span class="text-muted-foreground"
						>Slot {slot.id} - {slot.is_processing ? 'active' : 'idle'}</span
					>

					<span class="font-mono"
						>{typeof slot.n_prompt_tokens === 'number'
							? formatParameters(slot.n_prompt_tokens)
							: '-'} / {formatParameters(slot.n_ctx)}</span
					>
				</div>
			{/each}
		</div>
	{/if}
</div>
