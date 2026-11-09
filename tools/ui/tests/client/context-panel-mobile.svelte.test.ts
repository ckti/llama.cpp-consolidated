// Guards the phone shape of the context panel: a phone shows it in a drawer, while a
// wider screen keeps the card anchored above the dial.

import ContextGaugePopup from '$lib/components/app/chat/ChatForm/ChatFormContextGauge/ContextGaugePopup.svelte';
import ContextGaugeSlots from '$lib/components/app/chat/ChatForm/ChatFormContextGauge/ContextGaugeSlots.svelte';
import { gaugePopup } from '$lib/components/app/chat/ChatForm/ChatFormContextGauge/gauge-popup.svelte';
import { ChatService } from '$lib/services';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const PHONE = { height: 844, width: 390 };
const DESKTOP = { height: 900, width: 1280 };

describe('context panel on a phone', () => {
	beforeEach(async () => {
		gaugePopup.open = false;
	});

	afterEach(async () => {
		gaugePopup.open = false;
		await page.viewport(DESKTOP.width, DESKTOP.height);
	});

	it('shows the panel in a drawer', async () => {
		await page.viewport(PHONE.width, PHONE.height);

		const screen = render(ContextGaugePopup);

		gaugePopup.open = true;

		await expect
			.element(screen.getByRole('heading', { name: 'Context per conversation' }))
			.toBeVisible();
	});

	it('keeps the anchored card on a wider screen', async () => {
		await page.viewport(DESKTOP.width, DESKTOP.height);

		const screen = render(ContextGaugePopup);

		gaugePopup.open = true;

		await expect.element(screen.getByRole('status')).toBeVisible();
	});
});

describe('server slots', () => {
	afterEach(() => vi.restoreAllMocks());

	it('requests the selected model without starting it', async () => {
		const fetchSlots = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
			new Response(JSON.stringify([{ id: 0, is_processing: false, n_ctx: 65536 }]), {
				status: 200
			})
		);

		await ChatService.getSlots('org/model');

		expect(fetchSlots).toHaveBeenCalledWith(
			expect.stringContaining('model=org%2Fmodel&autoload=false'),
			expect.any(Object)
		);
	});

	it('shows each slot and its reported context', async () => {
		const getSlots = vi.spyOn(ChatService, 'getSlots').mockResolvedValue([
			{ id: 0, is_processing: true, n_ctx: 65536, n_prompt_tokens: 1856 },
			{ id: 1, is_processing: false, n_ctx: 65536 }
		]);
		const screen = render(ContextGaugeSlots, { model: 'test-model' });

		await expect.element(screen.getByText('Slot 0 - active')).toBeVisible();
		await expect.element(screen.getByText('1.86K / 65.54K')).toBeVisible();
		await expect.element(screen.getByText('Slot 1 - idle')).toBeVisible();
		await expect.element(screen.getByText('- / 65.54K')).toBeVisible();
		expect(getSlots).toHaveBeenCalledWith('test-model', expect.any(AbortSignal));
	});

	it('shows when slot data is unavailable', async () => {
		vi.spyOn(ChatService, 'getSlots').mockRejectedValue(new Error('unavailable'));
		const screen = render(ContextGaugeSlots, { model: null });

		await expect.element(screen.getByText('Slot usage is unavailable.')).toBeVisible();
	});
});
