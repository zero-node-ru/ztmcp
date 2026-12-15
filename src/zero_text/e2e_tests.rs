#![cfg(feature = "web-rag")]

use super::harness::{
    BasaltHookAction, BinaryToolCommand, ByteFallbackEncoder, HarnessEvent, SpoilerCategory,
    TokenEncoder, ToolCommandKind, ZeroTextHarness,
};
use super::{SharedRingBuffer, TOOL_CLOSE_ID, TOOL_EXEC_ID, TOOL_OPEN_ID};
use std::sync::Arc;

#[test]
fn full_cycle_tool_open_snapshot_obscura_filter_rollback() {
    let encoder = ByteFallbackEncoder;
    let ring = SharedRingBuffer::new(4096);
    let mut harness =
        ZeroTextHarness::with_encoder_and_ring(Arc::new(encoder), ring.clone());
    harness.set_category(SpoilerCategory::Web);

    // Simulated Gated DeltaNet recurrent state + KV position before <|tool_open|>.
    let initial_layers = b"deltanet-layer0:deadbeef;layer1:cafebabe".to_vec();
    harness.set_engine_state(258, initial_layers.clone());

    let noisy_html = r#"
    <html>
      <head>
        <title>Ignore me</title>
        <script>window.analytics = "tracking script noise";</script>
        <script type="application/ld+json">
          {"@context":"https://schema.org","@type":"Product","name":"Solar Powered Sensor"}
        </script>
        <style>.hidden { display: none; }</style>
      </head>
      <body>
        <nav><a href="/">Home menu noise</a></nav>
        <main>
          <h1>Solar Powered Sensor Review</h1>
          <p>This sensor measures sunlight intensity and reports over the network.</p>
          <div class="ad-banner">Buy cheap shoes advertisement noise</div>
          <p>Battery life reaches two years in low power mode.</p>
        </main>
        <footer>Footer legal noise</footer>
      </body>
    </html>
    "#;

    let expected_command = BinaryToolCommand::new(
        SpoilerCategory::Web,
        ToolCommandKind::WebFilterHtml {
            html: noisy_html.to_string(),
            query: "solar sensor sunlight battery".to_string(),
        },
    );
    let command = expected_command.clone();
    let command_tokens = encoder.encode_bytes(&command.encode());
    let command_token_count = command_tokens.len();

    // 1) Normal tokens + <|tool_open|>: snapshot position/DeltaNet + spoiler tokens.
    let open_events = harness.process_verified_batch(&[101, 102, TOOL_OPEN_ID]);
    assert_eq!(
        open_events
            .iter()
            .filter(|e| matches!(e, HarnessEvent::Forward(_)))
            .count(),
        2
    );
    let snapshot_event = open_events
        .iter()
        .find_map(|e| match e {
            HarnessEvent::Snapshot {
                pos_start,
                snapshot,
                spoiler_tokens,
            } => Some((*pos_start, snapshot.clone(), spoiler_tokens.clone())),
            _ => None,
        })
        .expect("expected snapshot event on tool_open");
    assert_eq!(snapshot_event.0, 260);
    assert_eq!(snapshot_event.1.layer_states, initial_layers);
    assert!(snapshot_event.1.verify_hash());
    assert_eq!(
        encoder.decode_text(&snapshot_event.2),
        SpoilerCategory::Web.header()
    );

    // Spoiler tokens were pushed as raw u32 into SharedRingBuffer.
    let mut spoiler_popped = Vec::new();
    while let Some(t) = ring.try_pop() {
        spoiler_popped.push(t);
    }
    assert_eq!(encoder.decode_text(&spoiler_popped), "[WEB]");

    // 2) Binary command + <|tool_exec|>, then noisy intermediate tokens + <|tool_close|>.
    let junk_a: u32 = 0xDEAD_BEEF;
    let junk_b: u32 = 0xCAFE_BABE;
    let mut rest = command_tokens;
    rest.push(TOOL_EXEC_ID);
    rest.push(junk_a);
    rest.push(junk_b);
    rest.push(TOOL_CLOSE_ID);
    rest.push(103);

    let events = harness.process_verified_batch(&rest);

    let exec_facts = events
        .iter()
        .find_map(|e| match e {
            HarnessEvent::ToolExecuted {
                command,
                fact_tokens_u32,
            } => {
                assert_eq!(command.as_ref(), Some(&expected_command));
                Some(fact_tokens_u32.clone())
            }
            _ => None,
        })
        .expect("expected ToolExecuted event");
    assert!(!exec_facts.is_empty());
    let facts_text = encoder.decode_text(&exec_facts);
    assert!(facts_text.contains("Solar Powered Sensor"));
    assert!(facts_text.contains("sunlight"));
    assert!(!facts_text.contains("menu noise"));
    assert!(!facts_text.contains("cheap shoes"));
    assert!(!facts_text.contains("advertisement"));
    assert!(!facts_text.contains("Footer legal noise"));
    assert!(!facts_text.contains("tracking script noise"));
    assert!(!facts_text.contains("display: none"));
    assert!(exec_facts.iter().all(|t| *t != junk_a && *t != junk_b));

    let action = events
        .iter()
        .find_map(|e| match e {
            HarnessEvent::HookAction(action) => Some(action.clone()),
            _ => None,
        })
        .expect("expected HookAction event on tool_close");
    match action {
        BasaltHookAction::RollbackAndPrefill {
            ref truncate_to_pos,
            ref restored_state,
            ref fact_tokens_u32,
        } => {
            assert_eq!(*truncate_to_pos, 260);
            assert_eq!(restored_state.layer_states, initial_layers);
            assert_eq!(restored_state.state_hash, snapshot_event.1.state_hash);
            assert!(restored_state.verify_hash());
            assert_eq!(*fact_tokens_u32, exec_facts);
            assert_eq!(harness.last_hook_action(), Some(&action));
        }
    }

    // Clean fact tokens are also streamed through the shared ring as raw u32.
    let mut ring_facts = Vec::new();
    while let Some(t) = ring.try_pop() {
        ring_facts.push(t);
    }
    assert_eq!(ring_facts, exec_facts);

    // Intermediate command/junk tail was discarded; trailing token 103 forwarded.
    assert_eq!(harness.phase(), super::InterceptPhase::Idle);
    assert_eq!(
        events
            .iter()
            .filter_map(|e| match e {
                HarnessEvent::Forward(t) => Some(*t),
                _ => None,
            })
            .collect::<Vec<_>>(),
        vec![103]
    );
    assert!(harness.discarded_tokens() >= command_token_count + 2);
}
