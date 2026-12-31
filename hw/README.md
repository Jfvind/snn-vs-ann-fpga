```mermaid
flowchart TB
    json[("config/network.json")]

    subgraph top ["top/"]
        Top["Top.scala<br/>Board · Top · GenTop"]
    end

    subgraph common ["common/"]
        Config["Config.scala<br/>NetConfig"]
        FP["FixedPoint.scala<br/>widths · clamp · requant"]
        Mem["Memories.scala<br/>WeightMem · SyncRam"]
        Seq["LayerSequencer.scala"]
        Acc["Accelerator.scala<br/>AccelIO · DummyAccel"]
        Uart["Uart.scala<br/>UartRx · UartTx"]
        Proto["HostProtocol.scala"]
    end

    subgraph future ["ann/ · snn/ (coming)"]
        ANN["AnnAccel"]
        SNN["SnnCore"]
    end

    json --> Config
    Config --> FP
    Config --> Top
    Top --> Uart
    Top --> Proto
    Top --> Acc
    Proto --> Acc
    Acc --> Seq
    ANN -. extends .-> Acc
    SNN -. extends .-> Acc
    ANN -.-> Mem
    ANN -.-> FP
    ANN -.-> Seq
    SNN -.-> Mem
    SNN -.-> FP
```

```mermaid
stateDiagram-v2
    [*] --> Idle

    Idle --> Pixels: 0x01 image
    Idle --> Cnt0: 0x02 events
    Idle --> Send: 0x7F ping / unknown cmd (error)

    Pixels --> Pixels: pixel byte
    Pixels --> Start: last pixel (nIn)

    Cnt0 --> Cnt1: count low byte
    Cnt1 --> Ev0: count high byte
    Cnt1 --> Start: count = 0
    Ev0 --> Ev1: event low byte
    Ev1 --> Ev0: event high byte, more events
    Ev1 --> Start: last event

    Start --> Run: queue empty, start pulse
    Run --> Run: cycles++
    Run --> Send: accel done

    Send --> Send: byte sent
    Send --> Idle: last byte sent
```