import {
  DynamoDBClient,
} from '@aws-sdk/client-dynamodb';
import {
  DynamoDBDocumentClient,
  GetCommand,
  QueryCommand,
  ScanCommand,
} from '@aws-sdk/lib-dynamodb';

const ddbClient = new DynamoDBClient({ region: process.env.AWS_REGION || 'ap-south-1' });
const ddb = DynamoDBDocumentClient.from(ddbClient);

const TABLE_NAME = process.env.AUDIT_TABLE_NAME;

const corsHeaders = {
  'Content-Type': 'application/json',
  'Access-Control-Allow-Origin': '*',
};

export const handler = async (event) => {
  console.log('Audits API event:', JSON.stringify(event, null, 2));

  try {
    if (event.requestContext?.http?.method === 'OPTIONS') {
      return { statusCode: 200, headers: corsHeaders, body: '' };
    }

    const auditId = event.pathParameters?.auditId;

    if (auditId) {
      return await getAudit(auditId);
    }

    return await listAudits(event.queryStringParameters || {});
  } catch (error) {
    console.error('Audits API error:', error);
    return {
      statusCode: 500,
      headers: corsHeaders,
      body: JSON.stringify({ success: false, error: error.message || 'Unknown error' }),
    };
  }
};

/**
 * GET /audits/{auditId}
 */
async function getAudit(auditId) {
  const result = await ddb.send(
    new GetCommand({ TableName: TABLE_NAME, Key: { auditId } })
  );

  if (!result.Item) {
    return {
      statusCode: 404,
      headers: corsHeaders,
      body: JSON.stringify({ success: false, error: `Audit ${auditId} not found` }),
    };
  }

  return {
    statusCode: 200,
    headers: corsHeaders,
    body: JSON.stringify({ success: true, audit: result.Item }),
  };
}

/**
 * GET /audits?claimId=&s3Key=&filename=&limit=&nextToken=
 *
 * Supports filtering by exactly one of claimId / s3Key / filename via the
 * matching GSI. With no filter, falls back to a table scan (fine for a
 * portfolio-scale audit table; swap for a date-range GSI query if volume grows).
 */
async function listAudits(params) {
  const { claimId, s3Key, filename, limit, nextToken } = params;
  const queryLimit = limit ? parseInt(limit, 10) : 25;
  const exclusiveStartKey = nextToken ? JSON.parse(Buffer.from(nextToken, 'base64').toString('utf-8')) : undefined;

  let command;

  if (claimId) {
    command = new QueryCommand({
      TableName: TABLE_NAME,
      IndexName: 'ClaimIdIndex',
      KeyConditionExpression: 'claimId = :claimId',
      ExpressionAttributeValues: { ':claimId': claimId },
      ScanIndexForward: false, // newest first (createdAt is the range key)
      Limit: queryLimit,
      ExclusiveStartKey: exclusiveStartKey,
    });
  } else if (s3Key) {
    command = new QueryCommand({
      TableName: TABLE_NAME,
      IndexName: 'S3KeyIndex',
      KeyConditionExpression: 's3Key = :s3Key',
      ExpressionAttributeValues: { ':s3Key': s3Key },
      Limit: queryLimit,
      ExclusiveStartKey: exclusiveStartKey,
    });
  } else if (filename) {
    command = new QueryCommand({
      TableName: TABLE_NAME,
      IndexName: 'FilenameIndex',
      KeyConditionExpression: 'filename = :filename',
      ExpressionAttributeValues: { ':filename': filename },
      ScanIndexForward: false,
      Limit: queryLimit,
      ExclusiveStartKey: exclusiveStartKey,
    });
  } else {
    command = new ScanCommand({
      TableName: TABLE_NAME,
      Limit: queryLimit,
      ExclusiveStartKey: exclusiveStartKey,
    });
  }

  const result = await ddb.send(command);

  const items = (result.Items || []).sort(
    (a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime()
  );

  const responseNextToken = result.LastEvaluatedKey
    ? Buffer.from(JSON.stringify(result.LastEvaluatedKey)).toString('base64')
    : null;

  return {
    statusCode: 200,
    headers: corsHeaders,
    body: JSON.stringify({
      success: true,
      count: items.length,
      audits: items,
      nextToken: responseNextToken,
    }),
  };
}
