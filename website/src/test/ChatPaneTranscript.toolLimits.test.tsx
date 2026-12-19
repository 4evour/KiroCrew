/**
 * A bot's own chat on the Members page draws through `ChatPane`, so its
 * tool-limits card offers "Open <bot>" only when the host's opener reaches the
 * pane's renderers (`useChatPaneRenderers` -> `onOpenCapabilities`).
 */
import { describe, it, expect, vi } from 'vitest'
import { fireEvent, screen } from '@testing-library/react'
import { renderWithProviders } from './helpers'
import { useChatPaneRenderers } from '../components/ChatPaneTranscript'
import { resolveRenderer, type MessageRenderContext } from '../app-sdk/messageRenderers'
import type { ChatPaneProps } from '../components/ChatPaneProps'
import type { ChatMessage } from '../types'

const toolLimits = {
  role: 'error',
  cls: '',
  content: 'capability_tool_limits_unsupported: x',
  meta: { notice: 'capability_tool_limits_unsupported', notice_args: { setting: 'Codex' }, member: 'reviewer' },
} as ChatMessage

function Pane({ onOpenCapabilities }: { onOpenCapabilities?: ChatPaneProps['onOpenCapabilities'] }) {
  const { renderers } = useChatPaneRenderers({
    slotKey: 'member-reviewer',
    busyMode: 'split',
    crewmateTranscript: undefined,
    messages: [toolLimits],
    onOpenCapabilities,
    resume: { continuable: false, interrupted: false, continuing: false, onContinue: () => {} },
  })
  const ctx = {
    index: 0,
    messages: [toolLimits],
    running: false,
    key: 'k0',
    hideCardOwnedOAuth: false,
    autoDeniedIds: new Set<string>(),
    wrapper: (children) => children,
    row: (children) => children,
  } as MessageRenderContext
  return <>{resolveRenderer(toolLimits, renderers)?.render(toolLimits, ctx)}</>
}

describe('a tool-limits card in a bot chat pane', () => {
  it('opens the bot through the host', () => {
    const open = vi.fn()
    renderWithProviders(<Pane onOpenCapabilities={open} />)
    fireEvent.click(screen.getByTestId('error-card-open-bot'))
    expect(open).toHaveBeenCalledWith('reviewer', 'profile')
  })

  it('offers no button where the host cannot open settings', () => {
    renderWithProviders(<Pane />)
    expect(screen.getByTestId('error-card')).toBeInTheDocument()
    expect(screen.queryByTestId('error-card-open-bot')).toBeNull()
  })
})
