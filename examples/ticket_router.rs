//! General-purpose example: routing incoming support messages into typed
//! `Choice` + `Score` + `Noul` heads locally in sub-microsecond latency.
//!
//! Shows how Klarion Reflex works for any domain, not just web security.

use klarion_reflex::{
    define_choice, train_reflex, HeadTarget, RecordView, Schema, TrainConfig, TrainingSample,
};

define_choice! {
    pub enum Department {
        Returns,
        Shipping,
        Billing,
        Technical,
    }
}

fn main() {
    // Define three parallel decision heads evaluated off one shared forward pass.
    let schema = Schema::builder("support-triage-v1")
        .choice("department", &["returns", "shipping", "billing", "technical"])
        .score("urgency", &["low", "normal", "high", "critical"])
        .noul("wants_refund", 0.50)
        .build()
        .expect("valid schema");

    // Small labeled training set (real deployments feed historical tickets).
    let raw_examples = [
        (
            "My running shoes arrived in the wrong size, can I swap or get a refund?",
            Department::Returns,
            1,
            true,
        ),
        (
            "The jacket came damaged with a broken zipper, I want a refund please",
            Department::Returns,
            2,
            true,
        ),
        (
            "Wrong item inside my box, need a return label for a refund",
            Department::Returns,
            1,
            true,
        ),
        (
            "Where is my package? Tracking has been stuck in transit for six days",
            Department::Shipping,
            2,
            false,
        ),
        (
            "Delivery driver left my parcel at the wrong address, order is lost",
            Department::Shipping,
            3,
            false,
        ),
        (
            "Can you update the shipping address before dispatch?",
            Department::Shipping,
            1,
            false,
        ),
        (
            "You charged my credit card twice on this invoice, refund the duplicate charge!",
            Department::Billing,
            3,
            true,
        ),
        (
            "Need a VAT receipt for last month's subscription payment",
            Department::Billing,
            0,
            false,
        ),
        (
            "My promo code discount wasn't applied to my invoice total",
            Department::Billing,
            1,
            false,
        ),
        (
            "Production API is returning HTTP 502 errors after our webhook deploy!!",
            Department::Technical,
            3,
            false,
        ),
        (
            "SDK throws timeout exceptions on login and our dashboard will not load",
            Department::Technical,
            2,
            false,
        ),
        (
            "How do I rotate my OAuth client secret via the CLI?",
            Department::Technical,
            0,
            false,
        ),
    ];

    // Repeat a few times so the mini-corpus runs cleanly through SGD epochs.
    let mut samples = Vec::new();
    for _ in 0..8 {
        for &(text, dept, urgency, refund) in &raw_examples {
            let rec = RecordView::from_text(text).field("channel", "web_chat");
            samples.push(TrainingSample::from_record(
                &rec,
                vec![
                    HeadTarget::Choice(dept.to_index()),
                    HeadTarget::Score(urgency),
                    HeadTarget::Noul(if refund { 1.0 } else { 0.0 }),
                ],
            ));
        }
    }

    let (engine, report) =
        train_reflex(schema, &samples, &samples, &TrainConfig::default()).expect("trained");

    println!("Trained general-purpose classifier (loss={:.4})", report.final_train_loss);

    let incoming = [
        "My sneakers showed up two sizes too small, can I swap or get a refund?",
        "Double billed on my Visa card this morning, please refund the extra charge!",
        "Our production webhook endpoint keeps getting 502 timeouts!!",
        "Package tracking hasn't moved since Monday, is it lost?",
    ];

    for msg in incoming {
        let rec = RecordView::from_text(msg).field("channel", "web_chat");
        let frame = engine.classify_record(&rec);

        let dept = frame.heads[0].into_typed_choice::<Department, 4>().unwrap();
        let urgency = frame.heads[1].into_score::<4>().unwrap();
        let wants_refund = frame.heads[2].as_noul().unwrap();

        println!(
            "\"{msg}\"\n  -> dept={:?} (conf={:.2}) | urgency={:.2}/3 | wants_refund={:.2} ({}) | tier={:?}",
            dept.choice,
            dept.confidence,
            urgency.expected,
            wants_refund.prob,
            wants_refund.triggered(),
            frame.tier
        );
    }
}
