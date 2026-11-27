import Foundation
import JianshanDomain
#if canImport(CoreBluetooth)
import CoreBluetooth
#endif
#if canImport(Network)
import Network
#endif

/// Phase 1 manual GCP coordinate entry source.
public actor ManualInputSource: GNSSDataSource {
    public nonisolated let sourceName = "手动录入"
    public nonisolated let connectionState: AsyncStream<GNSSConnectionState>
    public nonisolated let coordinateStream: AsyncStream<GNSSCoordinate>

    private let stateCont: AsyncStream<GNSSConnectionState>.Continuation
    private let coordCont: AsyncStream<GNSSCoordinate>.Continuation

    public init() {
        var sCont: AsyncStream<GNSSConnectionState>.Continuation!
        self.connectionState = AsyncStream { sCont = $0 }
        self.stateCont = sCont

        var cCont: AsyncStream<GNSSCoordinate>.Continuation!
        self.coordinateStream = AsyncStream { cCont = $0 }
        self.coordCont = cCont
    }

    public func connect() async throws {
        stateCont.yield(.connected)
    }

    public func disconnect() async {
        stateCont.yield(.disconnected)
    }

    public func submit(_ coordinate: GNSSCoordinate) {
        coordCont.yield(coordinate)
    }
}

/// Phase 1 indoor replay source reading local NMEA-0183 text files.
public actor MockNMEASource: GNSSDataSource {
    public nonisolated let sourceName = "本地 NMEA 模拟源"
    public nonisolated let connectionState: AsyncStream<GNSSConnectionState>
    public nonisolated let coordinateStream: AsyncStream<GNSSCoordinate>

    private let stateCont: AsyncStream<GNSSConnectionState>.Continuation
    private let coordCont: AsyncStream<GNSSCoordinate>.Continuation
    private let parser = NMEA0183Parser()
    private let nmeaLines: [String]
    private var replayTask: Task<Void, Never>?

    public init(nmeaText: String) {
        self.nmeaLines = nmeaText
            .components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }

        var sCont: AsyncStream<GNSSConnectionState>.Continuation!
        self.connectionState = AsyncStream { sCont = $0 }
        self.stateCont = sCont

        var cCont: AsyncStream<GNSSCoordinate>.Continuation!
        self.coordinateStream = AsyncStream { cCont = $0 }
        self.coordCont = cCont
    }

    public func connect() async throws {
        stateCont.yield(.connecting)
        stateCont.yield(.connected)
        replayTask?.cancel()
        replayTask = Task {
            for line in nmeaLines {
                if Task.isCancelled { break }
                if let coord = parser.parse(sentence: line) {
                    coordCont.yield(coord)
                }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
        }
    }

    public func disconnect() async {
        replayTask?.cancel()
        replayTask = nil
        stateCont.yield(.disconnected)
    }
}

#if canImport(Network)
/// Phase 4 Plan B TCP socket client for receiving NMEA-0183 streams from Android RTKLIB / hotspot.
public actor TCPNMEASource: GNSSDataSource {
    public nonisolated let sourceName: String
    public nonisolated let connectionState: AsyncStream<GNSSConnectionState>
    public nonisolated let coordinateStream: AsyncStream<GNSSCoordinate>

    private let host: String
    private let port: UInt16
    private let stateCont: AsyncStream<GNSSConnectionState>.Continuation
    private let coordCont: AsyncStream<GNSSCoordinate>.Continuation
    private let parser = NMEA0183Parser()
    private var connection: NWConnection?
    private var buffer = ""

    public init(host: String, port: UInt16 = 9001) {
        self.host = host
        self.port = port
        self.sourceName = "TCP RTK (\(host):\(port))"

        var sCont: AsyncStream<GNSSConnectionState>.Continuation!
        self.connectionState = AsyncStream { sCont = $0 }
        self.stateCont = sCont

        var cCont: AsyncStream<GNSSCoordinate>.Continuation!
        self.coordinateStream = AsyncStream { cCont = $0 }
        self.coordCont = cCont
    }

    public func connect() async throws {
        stateCont.yield(.connecting)
        guard let nwPort = NWEndpoint.Port(rawValue: port) else {
            stateCont.yield(.failed)
            return
        }
        let conn = NWConnection(host: NWEndpoint.Host(host), port: nwPort, using: .tcp)
        self.connection = conn

        conn.stateUpdateHandler = { [stateCont] state in
            switch state {
            case .ready:
                stateCont.yield(.connected)
            case .failed:
                stateCont.yield(.failed)
            case .cancelled:
                stateCont.yield(.disconnected)
            default:
                break
            }
        }
        conn.start(queue: .global(qos: .utility))
        receiveLoop(conn)
    }

    public func disconnect() async {
        connection?.cancel()
        connection = nil
        stateCont.yield(.disconnected)
    }

    private func receiveLoop(_ conn: NWConnection) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 2048) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            Task {
                if let data, let chunk = String(data: data, encoding: .utf8) {
                    await self.ingest(chunk: chunk)
                }
                if !isComplete && error == nil {
                    await self.receiveLoop(conn)
                }
            }
        }
    }

    private func ingest(chunk: String) {
        buffer.append(chunk)
        let lines = buffer.components(separatedBy: "\n")
        buffer = lines.last ?? ""
        for line in lines.dropLast() {
            if let coord = parser.parse(sentence: line) {
                coordCont.yield(coord)
            }
        }
    }
}
#endif

#if canImport(CoreBluetooth)
/// Phase 4 Plan B BLE GATT Nordic UART NMEA receiver.
public final class BLENMEASource: NSObject, GNSSDataSource, @unchecked Sendable, CBCentralManagerDelegate, CBPeripheralDelegate {
    public let sourceName = "蓝牙 BLE RTK"
    public let connectionState: AsyncStream<GNSSConnectionState>
    public let coordinateStream: AsyncStream<GNSSCoordinate>

    private let stateCont: AsyncStream<GNSSConnectionState>.Continuation
    private let coordCont: AsyncStream<GNSSCoordinate>.Continuation
    private let parser = NMEA0183Parser()
    private var centralManager: CBCentralManager?
    private var peripheral: CBPeripheral?
    private var lineBuffer = ""

    private let uartServiceUUID = CBUUID(string: "6E400001-B5A3-F393-E0A9-E50E24DCCA9E")
    private let uartTXCharUUID = CBUUID(string: "6E400003-B5A3-F393-E0A9-E50E24DCCA9E")

    public override init() {
        var sCont: AsyncStream<GNSSConnectionState>.Continuation!
        self.connectionState = AsyncStream { sCont = $0 }
        self.stateCont = sCont

        var cCont: AsyncStream<GNSSCoordinate>.Continuation!
        self.coordinateStream = AsyncStream { cCont = $0 }
        self.coordCont = cCont
        super.init()
    }

    public func connect() async throws {
        stateCont.yield(.connecting)
        centralManager = CBCentralManager(delegate: self, queue: .global(qos: .utility))
    }

    public func disconnect() async {
        if let p = peripheral {
            centralManager?.cancelPeripheralConnection(p)
        }
        centralManager?.stopScan()
        stateCont.yield(.disconnected)
    }

    public func centralManagerDidUpdateState(_ central: CBCentralManager) {
        if central.state == .poweredOn {
            central.scanForPeripherals(withServices: [uartServiceUUID], options: nil)
        } else if central.state == .poweredOff || central.state == .unauthorized {
            stateCont.yield(.failed)
        }
    }

    public func centralManager(_ central: CBCentralManager, didDiscover peripheral: CBPeripheral, advertisementData: [String: Any], rssi RSSI: NSNumber) {
        self.peripheral = peripheral
        peripheral.delegate = self
        central.stopScan()
        central.connect(peripheral, options: nil)
    }

    public func centralManager(_ central: CBCentralManager, didConnect peripheral: CBPeripheral) {
        stateCont.yield(.connected)
        peripheral.discoverServices([uartServiceUUID])
    }

    public func peripheral(_ peripheral: CBPeripheral, didDiscoverServices error: Error?) {
        guard let services = peripheral.services else { return }
        for service in services where service.uuid == uartServiceUUID {
            peripheral.discoverCharacteristics([uartTXCharUUID], for: service)
        }
    }

    public func peripheral(_ peripheral: CBPeripheral, didDiscoverCharacteristicsFor service: CBService, error: Error?) {
        guard let chars = service.characteristics else { return }
        for char in chars where char.uuid == uartTXCharUUID {
            peripheral.setNotifyValue(true, for: char)
        }
    }

    public func peripheral(_ peripheral: CBPeripheral, didUpdateValueFor characteristic: CBCharacteristic, error: Error?) {
        guard let data = characteristic.value, let chunk = String(data: data, encoding: .utf8) else { return }
        lineBuffer.append(chunk)
        let lines = lineBuffer.components(separatedBy: "\n")
        lineBuffer = lines.last ?? ""
        for line in lines.dropLast() {
            if let coord = parser.parse(sentence: line) {
                coordCont.yield(coord)
            }
        }
    }
}
#endif
