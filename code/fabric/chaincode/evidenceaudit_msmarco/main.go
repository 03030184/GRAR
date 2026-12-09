package main

import (
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/hyperledger/fabric-contract-api-go/contractapi"
)

// SmartContract provides a lightweight audit chaincode for TDR-GNN-RAG.
// It stores batch-level commitments rather than full evidence contents.
//
// Supported audit layers:
//   - EvidenceRegistry
//   - RiskRegistry
//   - RetrievalLog
//   - AnswerCitationLog
//   - Manifest
//
// Each Register* function accepts:
//
//	key   string: on-chain key, e.g. batch::<run_id>::EvidenceRegistry::00001
//	value string: JSON-encoded batch commitment object
//
// This interface matches payload records of the form:
//
//	{"function": "...", "args": ["<onchain_key>", "<batch_json>"], ...}
type SmartContract struct {
	contractapi.Contract
}

type AuditRecord struct {
	Key          string `json:"key"`
	RecordType   string `json:"record_type"`
	Value        string `json:"value"`
	ValueHash    string `json:"value_hash,omitempty"`
	BatchID      string `json:"batch_id,omitempty"`
	BatchHash    string `json:"batch_hash,omitempty"`
	RunID        string `json:"run_id,omitempty"`
	AuditVersion string `json:"audit_version,omitempty"`
	NumRecords   int    `json:"num_records,omitempty"`
	CreatedAt    string `json:"created_at"`
	UpdatedAt    string `json:"updated_at"`
	TxID         string `json:"tx_id"`
}

type RegisterResult struct {
	Key          string `json:"key"`
	RecordType   string `json:"record_type"`
	BatchID      string `json:"batch_id,omitempty"`
	BatchHash    string `json:"batch_hash,omitempty"`
	RunID        string `json:"run_id,omitempty"`
	AuditVersion string `json:"audit_version,omitempty"`
	NumRecords   int    `json:"num_records,omitempty"`
	TxID         string `json:"tx_id"`
	Status       string `json:"status"`
}

type BatchPayload struct {
	AuditVersion     string `json:"audit_version,omitempty"`
	BatchHash        string `json:"batch_hash,omitempty"`
	BatchID          string `json:"batch_id,omitempty"`
	BatchIndex       int    `json:"batch_index,omitempty"`
	CreatedAt        string `json:"created_at,omitempty"`
	FirstRecordKey   string `json:"first_record_key,omitempty"`
	LastRecordKey    string `json:"last_record_key,omitempty"`
	NumRecords       int    `json:"num_records,omitempty"`
	OnchainKey       string `json:"onchain_key,omitempty"`
	OnchainValueHash string `json:"onchain_value_hash,omitempty"`
	RecordType       string `json:"record_type,omitempty"`
	RunID            string `json:"run_id,omitempty"`
}

func txTimestampUTC(ctx contractapi.TransactionContextInterface) (string, error) {
	ts, err := ctx.GetStub().GetTxTimestamp()
	if err != nil {
		return "", err
	}
	return time.Unix(ts.Seconds, int64(ts.Nanos)).UTC().Format(time.RFC3339Nano), nil
}

func normalizeRecordType(recordType string) string {
	return strings.TrimSpace(recordType)
}

func (s *SmartContract) registerBatch(ctx contractapi.TransactionContextInterface, key string, value string, expectedType string) (*RegisterResult, error) {
	key = strings.TrimSpace(key)
	value = strings.TrimSpace(value)
	expectedType = normalizeRecordType(expectedType)

	if key == "" {
		return nil, fmt.Errorf("empty key")
	}
	if value == "" {
		return nil, fmt.Errorf("empty batch value")
	}
	if expectedType == "" {
		return nil, fmt.Errorf("empty expected record type")
	}

	var payload BatchPayload
	if err := json.Unmarshal([]byte(value), &payload); err != nil {
		return nil, fmt.Errorf("invalid batch JSON: %v", err)
	}

	if strings.TrimSpace(payload.RecordType) == "" {
		payload.RecordType = expectedType
	}
	if payload.RecordType != expectedType {
		return nil, fmt.Errorf("record type mismatch: expected %s, got %s", expectedType, payload.RecordType)
	}

	if payload.OnchainKey != "" && payload.OnchainKey != key {
		return nil, fmt.Errorf("onchain_key mismatch: arg key=%s, payload onchain_key=%s", key, payload.OnchainKey)
	}

	existsBytes, err := ctx.GetStub().GetState(key)
	if err != nil {
		return nil, fmt.Errorf("failed to read existing state for %s: %v", key, err)
	}
	if existsBytes != nil {
		return nil, fmt.Errorf("record already exists: %s", key)
	}

	txID := ctx.GetStub().GetTxID()

	txTime, err := txTimestampUTC(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to get transaction timestamp: %v", err)
	}

	record := AuditRecord{
		Key:          key,
		RecordType:   expectedType,
		Value:        value,
		ValueHash:    payload.OnchainValueHash,
		BatchID:      payload.BatchID,
		BatchHash:    payload.BatchHash,
		RunID:        payload.RunID,
		AuditVersion: payload.AuditVersion,
		NumRecords:   payload.NumRecords,
		CreatedAt:    txTime,
		UpdatedAt:    txTime,
		TxID:         txID,
	}

	recordBytes, err := json.Marshal(record)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal audit record: %v", err)
	}

	if err := ctx.GetStub().PutState(key, recordBytes); err != nil {
		return nil, fmt.Errorf("failed to put state for %s: %v", key, err)
	}

	return &RegisterResult{
		Key:          key,
		RecordType:   expectedType,
		BatchID:      payload.BatchID,
		BatchHash:    payload.BatchHash,
		RunID:        payload.RunID,
		AuditVersion: payload.AuditVersion,
		NumRecords:   payload.NumRecords,
		TxID:         txID,
		Status:       "OK",
	}, nil
}

// RegisterEvidenceBatch stores an EvidenceRegistry batch commitment.
func (s *SmartContract) RegisterEvidenceBatch(ctx contractapi.TransactionContextInterface, key string, value string) (*RegisterResult, error) {
	return s.registerBatch(ctx, key, value, "EvidenceRegistry")
}

// RegisterRiskBatch stores a RiskRegistry batch commitment.
func (s *SmartContract) RegisterRiskBatch(ctx contractapi.TransactionContextInterface, key string, value string) (*RegisterResult, error) {
	return s.registerBatch(ctx, key, value, "RiskRegistry")
}

// RegisterRetrievalBatch stores a RetrievalLog batch commitment.
func (s *SmartContract) RegisterRetrievalBatch(ctx contractapi.TransactionContextInterface, key string, value string) (*RegisterResult, error) {
	return s.registerBatch(ctx, key, value, "RetrievalLog")
}

// RegisterAnswerCitationBatch stores an AnswerCitationLog batch commitment.
func (s *SmartContract) RegisterAnswerCitationBatch(ctx contractapi.TransactionContextInterface, key string, value string) (*RegisterResult, error) {
	return s.registerBatch(ctx, key, value, "AnswerCitationLog")
}

// RegisterAuditManifest stores the global audit manifest batch.
func (s *SmartContract) RegisterAuditManifest(ctx contractapi.TransactionContextInterface, key string, value string) (*RegisterResult, error) {
	return s.registerBatch(ctx, key, value, "Manifest")
}

// QueryRecord returns a stored audit record by key.
func (s *SmartContract) QueryRecord(ctx contractapi.TransactionContextInterface, key string) (*AuditRecord, error) {
	key = strings.TrimSpace(key)
	if key == "" {
		return nil, fmt.Errorf("empty key")
	}

	recordBytes, err := ctx.GetStub().GetState(key)
	if err != nil {
		return nil, fmt.Errorf("failed to read state for %s: %v", key, err)
	}
	if recordBytes == nil {
		return nil, fmt.Errorf("record not found: %s", key)
	}

	var record AuditRecord
	if err := json.Unmarshal(recordBytes, &record); err != nil {
		return nil, fmt.Errorf("failed to unmarshal record %s: %v", key, err)
	}

	// Backward compatibility: records written by earlier chaincode versions
	// may not contain updated_at. Fill it deterministically from created_at.
	if record.UpdatedAt == "" {
		record.UpdatedAt = record.CreatedAt
	}

	return &record, nil
}

// RecordExists checks whether a key exists.
func (s *SmartContract) RecordExists(ctx contractapi.TransactionContextInterface, key string) (bool, error) {
	key = strings.TrimSpace(key)
	if key == "" {
		return false, fmt.Errorf("empty key")
	}

	recordBytes, err := ctx.GetStub().GetState(key)
	if err != nil {
		return false, fmt.Errorf("failed to read state for %s: %v", key, err)
	}

	return recordBytes != nil, nil
}

// DeleteRecord is provided only for local test-network reset/debug.
// Do not use it in production experiments.
func (s *SmartContract) DeleteRecord(ctx contractapi.TransactionContextInterface, key string) error {
	key = strings.TrimSpace(key)
	if key == "" {
		return fmt.Errorf("empty key")
	}

	exists, err := s.RecordExists(ctx, key)
	if err != nil {
		return err
	}
	if !exists {
		return fmt.Errorf("record not found: %s", key)
	}

	return ctx.GetStub().DelState(key)
}

// GetRecordHistory returns the historical values of a key.
// Useful for demonstrating tamper-evident audit trails in Fabric.
func (s *SmartContract) GetRecordHistory(ctx contractapi.TransactionContextInterface, key string) ([]map[string]interface{}, error) {
	key = strings.TrimSpace(key)
	if key == "" {
		return nil, fmt.Errorf("empty key")
	}

	iter, err := ctx.GetStub().GetHistoryForKey(key)
	if err != nil {
		return nil, fmt.Errorf("failed to get history for %s: %v", key, err)
	}
	defer iter.Close()

	var results []map[string]interface{}
	for iter.HasNext() {
		mod, err := iter.Next()
		if err != nil {
			return nil, err
		}

		item := map[string]interface{}{
			"tx_id":     mod.TxId,
			"timestamp": mod.Timestamp.String(),
			"is_delete": mod.IsDelete,
			"value":     string(mod.Value),
		}
		results = append(results, item)
	}

	return results, nil
}

func main() {
	chaincode, err := contractapi.NewChaincode(new(SmartContract))
	if err != nil {
		panic(fmt.Sprintf("failed to create chaincode: %v", err))
	}

	if err := chaincode.Start(); err != nil {
		panic(fmt.Sprintf("failed to start chaincode: %v", err))
	}
}
