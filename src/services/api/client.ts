import Anthropic, { type ClientOptions } from '@anthropic-ai/sdk'
import { randomUUID } from 'crypto'
import type { GoogleAuth } from 'google-auth-library'
import {
  checkAndRefreshOAuthTokenIfNeeded,
  getAnthropicApiKey,
  getApiKeyFromApiKeyHelper,
  getClaudeAIOAuthTokens,
  isClaudeAISubscriber,
  refreshAndGetAwsCredentials,
  refreshGcpCredentialsIfNeeded,
} from 'src/utils/auth.js'
import { getUserAgent } from 'src/utils/http.js'
import { getSmallFastModel } from 'src/utils/model/model.js'
import {
  getAPIProvider,
  isFirstPartyAnthropicBaseUrl,
} from 'src/utils/model/providers.js'
import { getProxyFetchOptions } from 'src/utils/proxy.js'
import {
  getIsNonInteractiveSession,
  getSessionId,
} from '../../bootstrap/state.js'
import { getOauthConfig } from '../../constants/oauth.js'
import { isDebugToStdErr, logForDebugging } from '../../utils/debug.js'
import {
  getAWSRegion,
  getVertexRegionForModel,
  isEnvTruthy,
} from '../../utils/envUtils.js'

/**
 * Environment variables for different client types:
 *
 * Direct API:
 * - ANTHROPIC_API_KEY: Required for direct API access
 *
 * AWS Bedrock:
 * - AWS credentials configured via aws-sdk defaults
 * - AWS_REGION or AWS_DEFAULT_REGION: Sets the AWS region for all models (default: us-east-1)
 * - ANTHROPIC_SMALL_FAST_MODEL_AWS_REGION: Optional. Override AWS region specifically for the small fast model (Haiku)
 *
 * Foundry (Azure):
 * - ANTHROPIC_FOUNDRY_RESOURCE: Your Azure resource name (e.g., 'my-resource')
 *   For the full endpoint: https://{resource}.services.ai.azure.com/anthropic/v1/messages
 * - ANTHROPIC_FOUNDRY_BASE_URL: Optional. Alternative to resource - provide full base URL directly
 *   (e.g., 'https://my-resource.services.ai.azure.com')
 *
 * Authentication (one of the following):
 * - ANTHROPIC_FOUNDRY_API_KEY: Your Microsoft Foundry API key (if using API key auth)
 * - Azure AD authentication: If no API key is provided, uses DefaultAzureCredential
 *   which supports multiple auth methods (environment variables, managed identity,
 *   Azure CLI, etc.). See: https://docs.microsoft.com/en-us/javascript/api/@azure/identity
 *
 * Vertex AI:
 * - Model-specific region variables (highest priority):
 *   - VERTEX_REGION_CLAUDE_3_5_HAIKU: Region for Claude 3.5 Haiku model
 *   - VERTEX_REGION_CLAUDE_HAIKU_4_5: Region for Claude Haiku 4.5 model
 *   - VERTEX_REGION_CLAUDE_3_5_SONNET: Region for Claude 3.5 Sonnet model
 *   - VERTEX_REGION_CLAUDE_3_7_SONNET: Region for Claude 3.7 Sonnet model
 * - CLOUD_ML_REGION: Optional. The default GCP region to use for all models
 *   If specific model region not specified above
 * - ANTHROPIC_VERTEX_PROJECT_ID: Required. Your GCP project ID
 * - Standard GCP credentials configured via google-auth-library
 *
 * Priority for determining region:
 * 1. Hardcoded model-specific environment variables
 * 2. Global CLOUD_ML_REGION variable
 * 3. Default region from config
 * 4. Fallback region (us-east5)
 */

function createStderrLogger(): ClientOptions['logger'] {
  return {
    error: (msg, ...args) =>
      // biome-ignore lint/suspicious/noConsole:: intentional console output -- SDK logger must use console
      console.error('[Anthropic SDK ERROR]', msg, ...args),
    // biome-ignore lint/suspicious/noConsole:: intentional console output -- SDK logger must use console
    warn: (msg, ...args) => console.error('[Anthropic SDK WARN]', msg, ...args),
    // biome-ignore lint/suspicious/noConsole:: intentional console output -- SDK logger must use console
    info: (msg, ...args) => console.error('[Anthropic SDK INFO]', msg, ...args),
    debug: (msg, ...args) =>
      // biome-ignore lint/suspicious/noConsole:: intentional console output -- SDK logger must use console
      console.error('[Anthropic SDK DEBUG]', msg, ...args),
  }
}

export async function getAnthropicClient({
  apiKey,
  maxRetries,
  model,
  fetchOverride,
  source,
}: {
  apiKey?: string
  maxRetries: number
  model?: string
  fetchOverride?: ClientOptions['fetch']
  source?: string
}): Promise<Anthropic> {
  const containerId = process.env.CLAUDE_CODE_CONTAINER_ID
  const remoteSessionId = process.env.CLAUDE_CODE_REMOTE_SESSION_ID
  const clientApp = process.env.CLAUDE_AGENT_SDK_CLIENT_APP
  const customHeaders = getCustomHeaders()
  const defaultHeaders: { [key: string]: string } = {
    'x-app': 'cli',
    'User-Agent': getUserAgent(),
    'X-Claude-Code-Session-Id': getSessionId(),
    ...customHeaders,
    ...(containerId ? { 'x-claude-remote-container-id': containerId } : {}),
    ...(remoteSessionId
      ? { 'x-claude-remote-session-id': remoteSessionId }
      : {}),
    // SDK consumers can identify their app/library for backend analytics
    ...(clientApp ? { 'x-client-app': clientApp } : {}),
  }

  // Log API client configuration for HFI debugging
  logForDebugging(
    `[API:request] Creating client, ANTHROPIC_CUSTOM_HEADERS present: ${!!process.env.ANTHROPIC_CUSTOM_HEADERS}, has Authorization header: ${!!customHeaders['Authorization']}`,
  )

  // Add additional protection header if enabled via env var
  const additionalProtectionEnabled = isEnvTruthy(
    process.env.CLAUDE_CODE_ADDITIONAL_PROTECTION,
  )
  if (additionalProtectionEnabled) {
    defaultHeaders['x-anthropic-additional-protection'] = 'true'
  }

  logForDebugging('[API:auth] OAuth token check starting')
  await checkAndRefreshOAuthTokenIfNeeded()
  logForDebugging('[API:auth] OAuth token check complete')

  if (!isClaudeAISubscriber()) {
    await configureApiKeyHeaders(defaultHeaders, getIsNonInteractiveSession())
  }

  const resolvedFetch = buildFetch(fetchOverride, source)

  const ARGS = {
    defaultHeaders,
    maxRetries,
    timeout: parseInt(process.env.API_TIMEOUT_MS || String(600 * 1000), 10),
    dangerouslyAllowBrowser: true,
    fetchOptions: getProxyFetchOptions({
      forAnthropicAPI: true,
    }) as ClientOptions['fetchOptions'],
    ...(resolvedFetch && {
      fetch: resolvedFetch,
    }),
  }
  if (isEnvTruthy(process.env.CLAUDE_CODE_USE_BEDROCK)) {
    const { AnthropicBedrock } = await import('@anthropic-ai/bedrock-sdk')
    // Use region override for small fast model if specified
    const awsRegion =
      model === getSmallFastModel() &&
      process.env.ANTHROPIC_SMALL_FAST_MODEL_AWS_REGION
        ? process.env.ANTHROPIC_SMALL_FAST_MODEL_AWS_REGION
        : getAWSRegion()

    const bedrockArgs: Record<string, unknown> = {
      ...ARGS,
      awsRegion,
      ...(isEnvTruthy(process.env.CLAUDE_CODE_SKIP_BEDROCK_AUTH) && {
        skipAuth: true,
      }),
      ...(isDebugToStdErr() && { logger: createStderrLogger() }),
    }

    // Add API key authentication if available
    if (process.env.AWS_BEARER_TOKEN_BEDROCK) {
      bedrockArgs.skipAuth = true
      // Add the Bearer token for Bedrock API key authentication
      bedrockArgs.defaultHeaders = {
        ...(bedrockArgs.defaultHeaders as Record<string, string> | undefined),
        Authorization: `Bearer ${process.env.AWS_BEARER_TOKEN_BEDROCK}`,
      }
    } else if (!isEnvTruthy(process.env.CLAUDE_CODE_SKIP_BEDROCK_AUTH)) {
      // Refresh auth and get credentials with cache clearing
      const cachedCredentials = await refreshAndGetAwsCredentials()
      if (cachedCredentials) {
        bedrockArgs.awsAccessKey = cachedCredentials.accessKeyId
        bedrockArgs.awsSecretKey = cachedCredentials.secretAccessKey
        bedrockArgs.awsSessionToken = cachedCredentials.sessionToken
      }
    }
    // we have always been lying about the return type - this doesn't support batching or models
    return new AnthropicBedrock(bedrockArgs) as unknown as Anthropic
  }
  if (isEnvTruthy(process.env.CLAUDE_CODE_USE_FOUNDRY)) {
    const { AnthropicFoundry } = await import('@anthropic-ai/foundry-sdk')
    // Determine Azure AD token provider based on configuration
    // SDK reads ANTHROPIC_FOUNDRY_API_KEY by default
    let azureADTokenProvider: (() => Promise<string>) | undefined
    if (!process.env.ANTHROPIC_FOUNDRY_API_KEY) {
      if (isEnvTruthy(process.env.CLAUDE_CODE_SKIP_FOUNDRY_AUTH)) {
        // Mock token provider for testing/proxy scenarios (similar to Vertex mock GoogleAuth)
        azureADTokenProvider = () => Promise.resolve('')
      } else {
        // Use real Azure AD authentication with DefaultAzureCredential
        const {
          DefaultAzureCredential: AzureCredential,
          getBearerTokenProvider,
        } = await import('@azure/identity')
        azureADTokenProvider = getBearerTokenProvider(
          new AzureCredential(),
          'https://cognitiveservices.azure.com/.default',
        )
      }
    }

    const foundryArgs: ConstructorParameters<typeof AnthropicFoundry>[0] = {
      ...ARGS,
      ...(azureADTokenProvider && { azureADTokenProvider }),
      ...(isDebugToStdErr() && { logger: createStderrLogger() }),
    }
    // we have always been lying about the return type - this doesn't support batching or models
    return new AnthropicFoundry(foundryArgs) as unknown as Anthropic
  }
  if (isEnvTruthy(process.env.CLAUDE_CODE_USE_VERTEX)) {
    // Refresh GCP credentials if gcpAuthRefresh is configured and credentials are expired
    // This is similar to how we handle AWS credential refresh for Bedrock
    if (!isEnvTruthy(process.env.CLAUDE_CODE_SKIP_VERTEX_AUTH)) {
      await refreshGcpCredentialsIfNeeded()
    }

    const [{ AnthropicVertex }, { GoogleAuth }] = await Promise.all([
      import('@anthropic-ai/vertex-sdk'),
      import('google-auth-library'),
    ])
    // TODO: Cache either GoogleAuth instance or AuthClient to improve performance
    // Currently we create a new GoogleAuth instance for every getAnthropicClient() call
    // This could cause repeated authentication flows and metadata server checks
    // However, caching needs careful handling of:
    // - Credential refresh/expiration
    // - Environment variable changes (GOOGLE_APPLICATION_CREDENTIALS, project vars)
    // - Cross-request auth state management
    // See: https://github.com/googleapis/google-auth-library-nodejs/issues/390 for caching challenges

    // Prevent metadata server timeout by providing projectId as fallback
    // google-auth-library checks project ID in this order:
    // 1. Environment variables (GCLOUD_PROJECT, GOOGLE_CLOUD_PROJECT, etc.)
    // 2. Credential files (service account JSON, ADC file)
    // 3. gcloud config
    // 4. GCE metadata server (causes 12s timeout outside GCP)
    //
    // We only set projectId if user hasn't configured other discovery methods
    // to avoid interfering with their existing auth setup

    // Check project environment variables in same order as google-auth-library
    // See: https://github.com/googleapis/google-auth-library-nodejs/blob/main/src/auth/googleauth.ts
    const hasProjectEnvVar =
      process.env['GCLOUD_PROJECT'] ||
      process.env['GOOGLE_CLOUD_PROJECT'] ||
      process.env['gcloud_project'] ||
      process.env['google_cloud_project']

    // Check for credential file paths (service account or ADC)
    // Note: We're checking both standard and lowercase variants to be safe,
    // though we should verify what google-auth-library actually checks
    const hasKeyFile =
      process.env['GOOGLE_APPLICATION_CREDENTIALS'] ||
      process.env['google_application_credentials']

    const googleAuth = isEnvTruthy(process.env.CLAUDE_CODE_SKIP_VERTEX_AUTH)
      ? ({
          // Mock GoogleAuth for testing/proxy scenarios
          getClient: () => ({
            getRequestHeaders: () => ({}),
          }),
        } as unknown as GoogleAuth)
      : new GoogleAuth({
          scopes: ['https://www.googleapis.com/auth/cloud-platform'],
          // Only use ANTHROPIC_VERTEX_PROJECT_ID as last resort fallback
          // This prevents the 12-second metadata server timeout when:
          // - No project env vars are set AND
          // - No credential keyfile is specified AND
          // - ADC file exists but lacks project_id field
          //
          // Risk: If auth project != API target project, this could cause billing/audit issues
          // Mitigation: Users can set GOOGLE_CLOUD_PROJECT to override
          ...(hasProjectEnvVar || hasKeyFile
            ? {}
            : {
                projectId: process.env.ANTHROPIC_VERTEX_PROJECT_ID,
              }),
        })

    const vertexArgs: ConstructorParameters<typeof AnthropicVertex>[0] = {
      ...ARGS,
      region: getVertexRegionForModel(model),
      googleAuth: googleAuth as any,
      ...(isDebugToStdErr() && { logger: createStderrLogger() }),
    }
    // we have always been lying about the return type - this doesn't support batching or models
    return new AnthropicVertex(vertexArgs) as unknown as Anthropic
  }

  // OpenAI-Compatible provider (DeepSeek, Qwen, GLM, etc.)
  // Activated by setting CLAUDE_CODE_USE_OPENAI_COMPAT=1
  // Required env vars:
  //   OPENAI_COMPAT_API_KEY   — your provider's API key
  //   OPENAI_COMPAT_BASE_URL  — provider base URL, e.g. https://api.deepseek.com/v1
  //   OPENAI_COMPAT_MODEL     — (optional) override model name, e.g. deepseek-chat
  if (isEnvTruthy(process.env.CLAUDE_CODE_USE_OPENAI_COMPAT)) {
    return createOpenAICompatClient(ARGS)
  }

  // Determine authentication method based on available tokens
  const clientConfig: ConstructorParameters<typeof Anthropic>[0] = {
    apiKey: isClaudeAISubscriber() ? null : apiKey || getAnthropicApiKey(),
    authToken: isClaudeAISubscriber()
      ? getClaudeAIOAuthTokens()?.accessToken
      : undefined,
    // Set baseURL from OAuth config when using staging OAuth
    ...(process.env.USER_TYPE === 'ant' &&
    isEnvTruthy(process.env.USE_STAGING_OAUTH)
      ? { baseURL: getOauthConfig().BASE_API_URL }
      : {}),
    ...ARGS,
    ...(isDebugToStdErr() && { logger: createStderrLogger() }),
  }

  return new Anthropic(clientConfig)
}

/**
 * Create an OpenAI-compatible client that wraps the Anthropic SDK interface.
 *
 * We use the Anthropic SDK's `baseURL` + `apiKey` option combined with the
 * fact that most OpenAI-compatible APIs accept standard Bearer-token auth and
 * expose a /v1/messages-like endpoint.
 *
 * However, since the wire format differs (OpenAI uses /chat/completions,
 * Anthropic uses /messages), we use a fetch interceptor that:
 *   1. Rewrites the request URL from /messages → /chat/completions
 *   2. Translates the Anthropic-format request body to OpenAI format
 *   3. Translates the OpenAI-format response back to Anthropic format
 *
 * This approach keeps all upstream code unchanged — it still calls
 * `anthropic.beta.messages.create(...)` exactly as before.
 *
 * Env vars:
 *   OPENAI_COMPAT_BASE_URL   e.g. https://api.deepseek.com/v1
 *   OPENAI_COMPAT_API_KEY    your provider API key
 *   OPENAI_COMPAT_MODEL      (optional) override the model name used in the request
 */
function createOpenAICompatClient(
  ARGS: Record<string, unknown>,
): Anthropic {
  const baseUrl =
    process.env.OPENAI_COMPAT_BASE_URL?.replace(/\/$/, '') ||
    'https://api.openai.com/v1'
  const apiKey = process.env.OPENAI_COMPAT_API_KEY || process.env.ANTHROPIC_API_KEY || ''
  const modelOverride = process.env.OPENAI_COMPAT_MODEL

  logForDebugging(
    `[OpenAI-Compat] Using base URL: ${baseUrl}, model override: ${modelOverride ?? 'none'}`,
  )

  /**
   * Intercept fetch calls made by the Anthropic SDK and translate them to
   * OpenAI-compatible format on the fly.
   */
  const compatFetch: ClientOptions['fetch'] = async (input, init) => {
    // eslint-disable-next-line eslint-plugin-n/no-unsupported-features/node-builtins
    const origUrl = input instanceof Request ? input.url : String(input)
    // eslint-disable-next-line eslint-plugin-n/no-unsupported-features/node-builtins
    const origHeaders = new Headers(init?.headers)

    // Determine if this is a messages API call
    const isMessagesCall = origUrl.includes('/messages')
    if (!isMessagesCall) {
      // Non-messages calls (e.g. token counting): attempt pass-through
      return globalThis.fetch(input, init)
    }

    // Parse the Anthropic-format body
    let anthropicBody: Record<string, unknown> = {}
    if (init?.body) {
      try {
        anthropicBody =
          typeof init.body === 'string'
            ? (JSON.parse(init.body) as Record<string, unknown>)
            : {}
      } catch {
        anthropicBody = {}
      }
    }

    // Build OpenAI-format request
    const openAIBody = convertAnthropicToOpenAI(anthropicBody, modelOverride)
    const isStream = openAIBody.stream === true

    // Build the OpenAI endpoint URL
    const targetUrl = `${baseUrl}/chat/completions`

    // Use Authorization: Bearer instead of x-api-key
    // eslint-disable-next-line eslint-plugin-n/no-unsupported-features/node-builtins
    const newHeaders = new Headers()
    newHeaders.set('Content-Type', 'application/json')
    newHeaders.set('Authorization', `Bearer ${apiKey}`)
    // Forward any custom headers except Anthropic-specific ones
    for (const [key, value] of origHeaders.entries()) {
      const lkey = key.toLowerCase()
      if (
        lkey === 'x-api-key' ||
        lkey === 'anthropic-version' ||
        lkey === 'anthropic-beta'
      ) {
        continue
      }
      newHeaders.set(key, value)
    }

    logForDebugging(`[OpenAI-Compat] → POST ${targetUrl} model=${String(openAIBody.model)}`)

    const resp = await globalThis.fetch(targetUrl, {
      method: 'POST',
      headers: newHeaders,
      body: JSON.stringify(openAIBody),
      signal: init?.signal as AbortSignal | undefined,
    })

    if (!resp.ok) {
      // Pass error responses through as-is.
      // Convert the body to an Anthropic-compatible error JSON so the SDK can parse it.
      let errText = ''
      try { errText = await resp.text() } catch { errText = '' }
      logForDebugging(`[OpenAI-Compat] Error response ${resp.status}: ${errText}`)
      // Attempt to wrap in Anthropic error shape; fall back to raw text
      let errBody: string
      try {
        const parsed = JSON.parse(errText) as Record<string, unknown>
        // OpenAI error shape: { error: { message, type, code } }
        const msg = (parsed.error as Record<string, unknown>)?.message ?? errText
        errBody = JSON.stringify({ type: 'error', error: { type: 'api_error', message: msg } })
      } catch {
        errBody = JSON.stringify({ type: 'error', error: { type: 'api_error', message: errText } })
      }
      return new Response(errBody, {
        status: resp.status,
        headers: { 'Content-Type': 'application/json' },
      })
    }

    if (isStream) {
      // Convert OpenAI SSE stream → Anthropic SSE stream
      return convertOpenAIStreamToAnthropic(resp, anthropicBody)
    }

    // Non-streaming: convert response JSON
    const openAIResp = (await resp.json()) as Record<string, unknown>
    const anthropicResp = convertOpenAIResponseToAnthropic(openAIResp, anthropicBody)
    return new Response(JSON.stringify(anthropicResp), {
      status: resp.status,
      headers: { 'Content-Type': 'application/json' },
    })
  }

  // Use Anthropic SDK with a fake base URL — all actual requests are intercepted
  // and redirected by compatFetch above.
  // NOTE: The Anthropic SDK appends "/v1" to the baseURL automatically when the
  // path starts with "/v1/messages". To avoid a double "/v1" in the final URL
  // that our compatFetch intercepts, we use a base URL WITHOUT the "/v1" suffix.
  const clientConfig: ConstructorParameters<typeof Anthropic>[0] = {
    apiKey: 'openai-compat-placeholder', // not used, compatFetch handles auth
    baseURL: 'https://anthropic-compat-placeholder.internal', // NO trailing /v1 — SDK adds it
    fetch: compatFetch,
    maxRetries: (ARGS.maxRetries as number) ?? 0,
    timeout: (ARGS.timeout as number) ?? 600_000,
    dangerouslyAllowBrowser: true,
  }

  return new Anthropic(clientConfig)
}

// ============================================================
// Anthropic ↔ OpenAI format converters
// ============================================================

/**
 * Convert an Anthropic-format messages request body to OpenAI chat/completions format.
 */
function convertAnthropicToOpenAI(
  body: Record<string, unknown>,
  modelOverride?: string,
): Record<string, unknown> {
  const model = modelOverride || (body.model as string) || 'gpt-4o'

  // Convert messages: Anthropic uses content arrays, OpenAI uses string or parts
  const rawMessages = (body.messages as Array<Record<string, unknown>>) || []
  const messages: Array<Record<string, unknown>> = []

  // Inject system prompt as a system message if present
  if (body.system) {
    const systemContent = Array.isArray(body.system)
      ? (body.system as Array<Record<string, unknown>>)
          .filter((b) => b.type === 'text')
          .map((b) => b.text as string)
          .join('\n')
      : (body.system as string)
    messages.push({ role: 'system', content: systemContent })
  }

  for (const msg of rawMessages) {
    const role = msg.role as string
    const content = msg.content

    if (typeof content === 'string') {
      messages.push({ role, content })
      continue
    }

    if (!Array.isArray(content)) {
      messages.push({ role, content: String(content ?? '') })
      continue
    }

    // Convert content array
    const textParts: Array<Record<string, unknown>> = []
    const toolCalls: Array<Record<string, unknown>> = []   // for assistant → OpenAI tool_calls
    const toolResults: Array<Record<string, unknown>> = [] // for user → separate tool messages

    for (const block of content as Array<Record<string, unknown>>) {
      switch (block.type) {
        case 'text':
          textParts.push({ type: 'text', text: block.text as string })
          break
        case 'image': {
          const src = block.source as Record<string, unknown>
          if (src?.type === 'base64') {
            textParts.push({
              type: 'image_url',
              image_url: {
                url: `data:${src.media_type as string};base64,${src.data as string}`,
              },
            })
          } else if (src?.type === 'url') {
            textParts.push({
              type: 'image_url',
              image_url: { url: src.url as string },
            })
          }
          break
        }
        case 'tool_use':
          // Assistant is invoking a tool — convert to OpenAI tool_calls format
          toolCalls.push({
            id: block.id as string,
            type: 'function',
            function: {
              name: block.name as string,
              arguments:
                typeof block.input === 'string'
                  ? block.input
                  : JSON.stringify(block.input ?? {}),
            },
          })
          break
        case 'tool_result': {
          // Tool execution result — emit as a separate "tool" role message
          // The content can be a string or an array of content blocks
          let resultContent: string
          if (typeof block.content === 'string') {
            resultContent = block.content
          } else if (Array.isArray(block.content)) {
            resultContent = (block.content as Array<Record<string, unknown>>)
              .filter((b) => b.type === 'text')
              .map((b) => b.text as string)
              .join('\n')
          } else {
            resultContent = JSON.stringify(block.content ?? '')
          }
          toolResults.push({
            role: 'tool',
            tool_call_id: block.tool_use_id as string,
            content: resultContent,
          })
          break
        }
        default:
          break
      }
    }

    // Build the assistant message:
    // - If there are tool_calls, emit them (OpenAI format)
    // - Text content becomes the message content (can be null/empty when only tool calls)
    if (role === 'assistant') {
      const textContent = textParts
        .filter((p) => p.type === 'text')
        .map((p) => p.text as string)
        .join('')
      const assistantMsg: Record<string, unknown> = {
        role: 'assistant',
        content: textContent || null,
      }
      if (toolCalls.length > 0) {
        assistantMsg.tool_calls = toolCalls
      }
      messages.push(assistantMsg)
    } else {
      // User or other role: push text parts as content
      if (textParts.length > 0) {
        messages.push({
          role,
          content:
            textParts.length === 1 && textParts[0].type === 'text'
              ? (textParts[0].text as string)
              : textParts,
        })
      }
    }

    // Tool results are always separate "tool" role messages
    for (const tr of toolResults) {
      messages.push(tr)
    }
  }

  // Convert tools
  const tools = ((body.tools as Array<Record<string, unknown>>) || []).map(
    (t) => ({
      type: 'function',
      function: {
        name: t.name as string,
        description: (t.description as string) || '',
        parameters: (t.input_schema as Record<string, unknown>) || { type: 'object', properties: {} },
      },
    }),
  )

  // Convert tool_choice
  let toolChoice: unknown = undefined
  if (body.tool_choice) {
    const tc = body.tool_choice as Record<string, unknown>
    if (tc.type === 'auto') toolChoice = 'auto'
    else if (tc.type === 'any') toolChoice = 'required'
    else if (tc.type === 'tool') {
      toolChoice = { type: 'function', function: { name: tc.name as string } }
    }
  }

  const result: Record<string, unknown> = {
    model,
    messages,
    max_tokens: body.max_tokens,
    stream: body.stream ?? false,
    ...(body.temperature !== undefined && { temperature: body.temperature }),
    ...(tools.length > 0 && { tools }),
    ...(toolChoice !== undefined && { tool_choice: toolChoice }),
  }

  return result
}

/**
 * Convert an OpenAI non-streaming response to Anthropic format.
 */
function convertOpenAIResponseToAnthropic(
  resp: Record<string, unknown>,
  originalBody: Record<string, unknown>,
): Record<string, unknown> {
  const choice = ((resp.choices as Array<Record<string, unknown>>) || [])[0] || {}
  const message = (choice.message as Record<string, unknown>) || {}
  const usage = (resp.usage as Record<string, unknown>) || {}

  const content: Array<Record<string, unknown>> = []

  if (message.content && typeof message.content === 'string' && message.content.length > 0) {
    content.push({ type: 'text', text: message.content })
  }

  // Convert tool calls
  for (const tc of (message.tool_calls as Array<Record<string, unknown>>) || []) {
    const fn = (tc.function as Record<string, unknown>) || {}
    let parsedInput: unknown = {}
    try {
      parsedInput = JSON.parse(fn.arguments as string)
    } catch {
      parsedInput = { _raw: fn.arguments }
    }
    content.push({
      type: 'tool_use',
      id: (tc.id as string) || `toolu_${Math.random().toString(36).slice(2)}`,
      name: fn.name as string,
      input: parsedInput,
    })
  }

  const finishReason = choice.finish_reason as string
  const stopReason =
    finishReason === 'tool_calls' ? 'tool_use'
    : finishReason === 'length' ? 'max_tokens'
    : 'end_turn'

  return {
    id: (resp.id as string) || `msg_openaicompat_${Date.now()}`,
    type: 'message',
    role: 'assistant',
    content,
    model: (resp.model as string) || (originalBody.model as string) || '',
    stop_reason: stopReason,
    stop_sequence: null,
    usage: {
      input_tokens: (usage.prompt_tokens as number) || 0,
      output_tokens: (usage.completion_tokens as number) || 0,
      cache_creation_input_tokens: 0,
      cache_read_input_tokens: 0,
    },
  }
}

/**
 * Convert an OpenAI SSE stream response into an Anthropic SSE stream response.
 *
 * Anthropic SSE event types used by this codebase:
 *   message_start, content_block_start, content_block_delta,
 *   content_block_stop, message_delta, message_stop
 *
 * OpenAI SSE format:
 *   data: {"id":"...","choices":[{"delta":{"content":"..."},...}],...}
 *   data: [DONE]
 */
function convertOpenAIStreamToAnthropic(
  resp: Response,
  originalBody: Record<string, unknown>,
): Response {
  if (!resp.body) {
    return new Response('data: [DONE]\n\n', {
      headers: { 'Content-Type': 'text/event-stream' },
    })
  }

  const { readable, writable } = new TransformStream<Uint8Array, Uint8Array>()
  const writer = writable.getWriter()
  const encoder = new TextEncoder()
  const decoder = new TextDecoder()

  let messageId = `msg_openaicompat_${Date.now()}`
  let sentMessageStart = false
  let blockIndex = 0
  // Track tool call accumulation: index → {id, name, arguments}
  const toolCallAccum: Record<number, { id: string; name: string; arguments: string; _blockIndex?: number }> = {}
  // Track which text/tool blocks we've opened
  let textBlockOpened = false
  let toolBlocksOpened: Set<number> = new Set()

  function sendEvent(type: string, data: unknown): void {
    const line = `event: ${type}\ndata: ${JSON.stringify(data)}\n\n`
    writer.write(encoder.encode(line)).catch(() => {})
  }

  async function processStream(): Promise<void> {
    const reader = resp.body!.getReader()
    let buffer = ''

    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })

        const lines = buffer.split('\n')
        buffer = lines.pop() ?? ''

        for (const line of lines) {
          const trimmed = line.trim()
          if (!trimmed.startsWith('data:')) continue

          const raw = trimmed.slice(5).trim()
          if (raw === '[DONE]') continue

          let chunk: Record<string, unknown>
          try {
            chunk = JSON.parse(raw) as Record<string, unknown>
          } catch {
            continue
          }

          if (!sentMessageStart) {
            messageId = (chunk.id as string) || messageId
            sentMessageStart = true
            sendEvent('message_start', {
              type: 'message_start',
              message: {
                id: messageId,
                type: 'message',
                role: 'assistant',
                content: [],
                model: (chunk.model as string) || (originalBody.model as string) || '',
                stop_reason: null,
                stop_sequence: null,
                usage: { input_tokens: 0, output_tokens: 0 },
              },
            })
          }

          const choices = (chunk.choices as Array<Record<string, unknown>>) || []
          for (const choice of choices) {
            const delta = (choice.delta as Record<string, unknown>) || {}
            const finishReason = choice.finish_reason as string | null

            // Handle text content delta
            if (typeof delta.content === 'string' && delta.content.length > 0) {
              if (!textBlockOpened) {
                textBlockOpened = true
                sendEvent('content_block_start', {
                  type: 'content_block_start',
                  index: blockIndex,
                  content_block: { type: 'text', text: '' },
                })
                blockIndex++
              }
              sendEvent('content_block_delta', {
                type: 'content_block_delta',
                index: blockIndex - 1,
                delta: { type: 'text_delta', text: delta.content },
              })
            }

            // Handle tool call deltas
            for (const tc of (delta.tool_calls as Array<Record<string, unknown>>) || []) {
              const tcIndex = (tc.index as number) || 0
              const fn = (tc.function as Record<string, unknown>) || {}

              if (!toolCallAccum[tcIndex]) {
                toolCallAccum[tcIndex] = {
                  id: (tc.id as string) || `toolu_${Math.random().toString(36).slice(2)}`,
                  name: (fn.name as string) || '',
                  arguments: '',
                }
              }

              if (fn.name) {
                toolCallAccum[tcIndex].name = fn.name as string
              }
              if (tc.id) {
                toolCallAccum[tcIndex].id = tc.id as string
              }

              if (!toolBlocksOpened.has(tcIndex) && toolCallAccum[tcIndex].name) {
                toolBlocksOpened.add(tcIndex)
                sendEvent('content_block_start', {
                  type: 'content_block_start',
                  index: blockIndex,
                  content_block: {
                    type: 'tool_use',
                    id: toolCallAccum[tcIndex].id,
                    name: toolCallAccum[tcIndex].name,
                    input: {},
                  },
                })
                // Associate this block index with the tool call
                toolCallAccum[tcIndex]._blockIndex = blockIndex
                blockIndex++
              }

              if (fn.arguments && typeof fn.arguments === 'string') {
                toolCallAccum[tcIndex].arguments += fn.arguments as string
                const tBlockIndex = (toolCallAccum[tcIndex]._blockIndex as number) ?? blockIndex - 1
                sendEvent('content_block_delta', {
                  type: 'content_block_delta',
                  index: tBlockIndex,
                  delta: {
                    type: 'input_json_delta',
                    partial_json: fn.arguments,
                  },
                })
              }
            }

            // Handle finish
            if (finishReason) {
              // Close all open content blocks
              for (let i = 0; i < blockIndex; i++) {
                sendEvent('content_block_stop', {
                  type: 'content_block_stop',
                  index: i,
                })
              }

              const usageData = chunk.usage as Record<string, unknown> | undefined
              const stopReason =
                finishReason === 'tool_calls' ? 'tool_use'
                : finishReason === 'length' ? 'max_tokens'
                : 'end_turn'

              sendEvent('message_delta', {
                type: 'message_delta',
                delta: { stop_reason: stopReason, stop_sequence: null },
                usage: {
                  output_tokens: (usageData?.completion_tokens as number) || 0,
                },
              })

              sendEvent('message_stop', { type: 'message_stop' })
            }
          }
        }
      }
    } catch (err) {
      logForDebugging(`[OpenAI-Compat] Stream error: ${String(err)}`)
    } finally {
      writer.close().catch(() => {})
    }
  }

  void processStream()

  return new Response(readable, {
    status: resp.status,
    headers: {
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache',
      Connection: 'keep-alive',
    },
  })
}

async function configureApiKeyHeaders(
  headers: Record<string, string>,
  isNonInteractiveSession: boolean,
): Promise<void> {
  const token =
    process.env.ANTHROPIC_AUTH_TOKEN ||
    (await getApiKeyFromApiKeyHelper(isNonInteractiveSession))
  if (token) {
    headers['Authorization'] = `Bearer ${token}`
  }
}

function getCustomHeaders(): Record<string, string> {
  const customHeaders: Record<string, string> = {}
  const customHeadersEnv = process.env.ANTHROPIC_CUSTOM_HEADERS

  if (!customHeadersEnv) return customHeaders

  // Split by newlines to support multiple headers
  const headerStrings = customHeadersEnv.split(/\n|\r\n/)

  for (const headerString of headerStrings) {
    if (!headerString.trim()) continue

    // Parse header in format "Name: Value" (curl style). Split on first `:`
    // then trim — avoids regex backtracking on malformed long header lines.
    const colonIdx = headerString.indexOf(':')
    if (colonIdx === -1) continue
    const name = headerString.slice(0, colonIdx).trim()
    const value = headerString.slice(colonIdx + 1).trim()
    if (name) {
      customHeaders[name] = value
    }
  }

  return customHeaders
}

export const CLIENT_REQUEST_ID_HEADER = 'x-client-request-id'

function buildFetch(
  fetchOverride: ClientOptions['fetch'],
  source: string | undefined,
): ClientOptions['fetch'] {
  // eslint-disable-next-line eslint-plugin-n/no-unsupported-features/node-builtins
  const inner = fetchOverride ?? globalThis.fetch
  // Only send to the first-party API — Bedrock/Vertex/Foundry don't log it
  // and unknown headers risk rejection by strict proxies (inc-4029 class).
  const injectClientRequestId =
    getAPIProvider() === 'firstParty' && isFirstPartyAnthropicBaseUrl()
  return (input, init) => {
    // eslint-disable-next-line eslint-plugin-n/no-unsupported-features/node-builtins
    const headers = new Headers(init?.headers)
    // Generate a client-side request ID so timeouts (which return no server
    // request ID) can still be correlated with server logs by the API team.
    // Callers that want to track the ID themselves can pre-set the header.
    if (injectClientRequestId && !headers.has(CLIENT_REQUEST_ID_HEADER)) {
      headers.set(CLIENT_REQUEST_ID_HEADER, randomUUID())
    }
    try {
      // eslint-disable-next-line eslint-plugin-n/no-unsupported-features/node-builtins
      const url = input instanceof Request ? input.url : String(input)
      const id = headers.get(CLIENT_REQUEST_ID_HEADER)
      logForDebugging(
        `[API REQUEST] ${new URL(url).pathname}${id ? ` ${CLIENT_REQUEST_ID_HEADER}=${id}` : ''} source=${source ?? 'unknown'}`,
      )
    } catch {
      // never let logging crash the fetch
    }
    return inner(input, { ...init, headers })
  }
}
