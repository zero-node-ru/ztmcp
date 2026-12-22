#![cfg(feature = "web-rag")]

use super::harness::{
    run_live_web_fetch_zero_text, run_live_web_fetch_zero_text_impl, BasaltHookAction,
    BinaryToolCommand, ByteFallbackEncoder, HarnessEvent, SpoilerCategory, TokenEncoder,
    ToolCommandKind, ZeroTextHarness,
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
    let junk_a: u32 = 0x0BAD;
    let junk_b: u32 = 0x0CAFE;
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

#[test]
fn live_web_fetch_runs_through_shared_ring_buffer() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let noisy_html = r#"
    <html>
      <head>
        <title>Ignore me</title>
        <script>window.analytics = "tracking script noise";</script>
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

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let html = noisy_html.to_string();
    let server = std::thread::spawn(move || {
        // The second live fetch uses the same URL and must be served from the
        // in-RAM parsed-page/embedding cache, so only one HTTP request arrives.
        for _ in 0..1 {
            let (mut socket, _) = listener.accept().unwrap();
            let mut request = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = socket.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                request.extend_from_slice(&buf[..n]);
                if request.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                html.len(),
                html
            );
            socket.write_all(response.as_bytes()).unwrap();
        }
    });

    let url = format!("http://{}/page", addr);

    // Public path used by the `web_fetch` dispatcher.
    let text =
        run_live_web_fetch_zero_text(&url, "solar sensor sunlight battery").unwrap();
    assert!(text.starts_with(&format!("web_fetch_zt {}", url)), "{text}");
    assert!(text.contains("discarded_u32="), "{text}");
    assert!(text.contains("fact_u32="), "{text}");
    assert!(text.contains("ring_u32="), "{text}");
    assert!(text.contains("budget="), "{text}");
    assert!(text.contains("Solar Powered Sensor Review"), "{text}");
    assert!(text.contains("sunlight"), "{text}");
    assert!(!text.contains("menu noise"), "{text}");
    assert!(!text.contains("cheap shoes"), "{text}");
    assert!(!text.contains("Footer legal noise"), "{text}");
    assert!(!text.contains("tracking script noise"), "{text}");
    assert!(!text.contains("900001"), "{text}");

    // Same cycle, with telemetry so the ring contents can be inspected.
    let (_text, telemetry) =
        run_live_web_fetch_zero_text_impl(&url, "solar sensor sunlight battery").unwrap();
    server.join().unwrap();

    let encoder = ByteFallbackEncoder;
    let spoiler = encoder.spoiler_tokens(SpoilerCategory::Web);
    assert_eq!(encoder.decode_text(&spoiler), "[WEB]");
    assert!(telemetry.ring_tokens.starts_with(&spoiler));
    assert_eq!(
        encoder.decode_text(&telemetry.ring_tokens[..spoiler.len()]),
        SpoilerCategory::Web.header()
    );
    let ring_facts = &telemetry.ring_tokens[spoiler.len()..];
    assert_eq!(ring_facts.len(), telemetry.fact_u32);
    assert_eq!(telemetry.ring_u32, telemetry.ring_tokens.len());
    assert_eq!(encoder.decode_text(ring_facts), telemetry.facts);
    assert!(telemetry.facts.contains("sunlight"));
    assert!(!telemetry.facts.contains("menu noise"));
    // Command tokens and the garbage tail are dropped, not forwarded.
    assert!(telemetry.discarded_u32 > 0);
}
